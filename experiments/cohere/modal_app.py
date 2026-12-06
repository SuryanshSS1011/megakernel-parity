"""Run the Cohere megakernel (North Mini Code, H100 only) on Modal.

One-time, CPU only (about 57 GiB into the mkparity-nmc-weights volume, no GPU billed):
  modal run experiments/cohere/modal_app.py::download

Smoke, 2 prompts x 3 reps x 64 tokens with the prefill-path verify, about 15 GPU-minutes
including weight load and JIT:
  modal run experiments/cohere/modal_app.py::main --limit 2 --reps 3 --ntok 64 --verify

Routing of the megakernel vs the prefill path, stock and split1 (cohere_router_diag.py):
  modal run experiments/cohere/modal_app.py::router

Speculative decoding verified inside the megakernel vs plain decoding (cohere_spec.py):
  modal run experiments/cohere/modal_app.py::spec --limit 2 --ntok 64 --check-upstream

The same at several sampling temperatures (seeded Gumbel-max), with a second plain run:
  modal run experiments/cohere/modal_app.py::spec --temps 0,0.5,1 --plain-reps 2 --ks 0

Cross-batch dependence: does row 0's output change with the other rows' prompts
(cohere_xbatch.py)?
  modal run experiments/cohere/modal_app.py::xbatch --probes 8 --batches 2,8

Arms (cohere_repeat.py): --variant stock|split1|fixed (split1: split-K 1 for O-proj and
router; fixed: split1 plus a tiling independent of batch size and context length),
--bs 8 adds a batch-position launch. The function timeout caps the H100 spend: 25 minutes
for runs of up to 2 prompts, 75 minutes otherwise; spec and xbatch take --timeout-min. Each run is also saved to the
mkparity-cohere-results volume under its tag. Results land in results/cohere/<gpu>/.

The image builds libmk_release.so with CMake and needs no GPU; the megakernel itself is
JIT-compiled at first launch for each tiling.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

COHERE_COMMIT = "67d0b9ca22ea3652796b715d1d1863459e0e2c3c"
NMC_REPO = "CohereLabs/North-Mini-Code-1.0"
NMC_REVISION = "d11e61a842617a22dc328552fa5bb86231ee4f37"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if modal.is_local() else Path("/root")
TIMEOUT_MIN = {"check": 25, "full": 75}
CKPT = "/weights/North-Mini-Code-1.0"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "libssl-dev")
    # flash-attn-3 needs einops, which the cu130 index does not carry.
    .pip_install("einops", "numpy", "ninja")
    .pip_install(
        "torch",
        "flash-attn-3==3.0.1",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install("transformers", "safetensors", "huggingface_hub")
    .run_commands(
        "git clone https://github.com/cohere-ai/cohere-megakernel /opt/cohere",
        f"cd /opt/cohere && git checkout {COHERE_COMMIT} && git submodule update --init --recursive",
        "cd /opt/cohere && git submodule status",
        "cd /opt/cohere && cmake -S . -B build -G Ninja -DPython_EXECUTABLE=$(which python) "
        "-DCMAKE_BUILD_TYPE=Release && cmake --build build",
    )
    .add_local_file(str(HERE / "cohere_repeat.py"), "/root/cohere_repeat.py")
    .add_local_file(str(HERE / "cohere_router_diag.py"), "/root/cohere_router_diag.py")
    .add_local_file(str(HERE / "cohere_spec.py"), "/root/cohere_spec.py")
    .add_local_file(str(HERE / "cohere_xbatch.py"), "/root/cohere_xbatch.py")
)
dl_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub[hf_transfer]"
)

app = modal.App("mkparity-cohere")
weights_vol = modal.Volume.from_name("mkparity-nmc-weights", create_if_missing=True)
results_vol = modal.Volume.from_name("mkparity-cohere-results", create_if_missing=True)


@app.function(
    image=dl_image,
    volumes={"/weights": weights_vol},
    timeout=60 * 60,
    cpu=4,
    secrets=[modal.Secret.from_name("huggingface")],
)
def fetch_weights() -> str:
    import os

    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    snapshot_download(NMC_REPO, revision=NMC_REVISION, local_dir=CKPT)
    weights_vol.commit()
    files = sorted(Path(CKPT).glob("*.safetensors"))
    return f"{len(files)} safetensors files, {sum(f.stat().st_size for f in files) / 2**30:.1f} GiB"


@app.function(
    image=image,
    gpu="H100!",  # "!" stops Modal from upgrading the request to an H200
    volumes={"/weights": weights_vol, "/results": results_vol},
    timeout=TIMEOUT_MIN["full"] * 60,
)
def run(prompts_jsonl: str, extra: list[str], tag: str) -> dict:
    import subprocess

    Path("/tmp/prompts.jsonl").write_text(prompts_jsonl)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(smi, flush=True)
    out = Path("/results") / tag / "run.json"
    subprocess.run(
        [
            "python",
            "/root/cohere_repeat.py",
            "--src",
            "/opt/cohere",
            "--lib",
            "/opt/cohere/build/libmk_release.so",
            "--checkpoint",
            CKPT,
            "--prompts",
            "/tmp/prompts.jsonl",
            "--out",
            str(out),
            *extra,
        ],
        check=True,
    )
    (out.parent / "nvidia_smi.txt").write_text(smi + "\n")
    results_vol.commit()
    return {"run": out.read_text(), "nvidia_smi": smi, "cohere_commit": COHERE_COMMIT}


@app.function(
    image=image,
    gpu="H100!",
    volumes={"/weights": weights_vol, "/results": results_vol},
    timeout=TIMEOUT_MIN["check"] * 60,
)
def router_diag(prompts_jsonl: str, ids: list[str], tag: str) -> str:
    import subprocess

    Path("/tmp/prompts.jsonl").write_text(prompts_jsonl)
    out = Path("/results") / tag / "router.json"
    cmd = ["python", "/root/cohere_router_diag.py", "--src", "/opt/cohere"]
    cmd += ["--lib", "/opt/cohere/build/libmk_release.so", "--checkpoint", CKPT]
    cmd += ["--prompts", "/tmp/prompts.jsonl", "--out", str(out), "--ids", *ids]
    subprocess.run(cmd, check=True)
    results_vol.commit()
    return out.read_text()


@app.function(
    image=image,
    gpu="H100!",
    volumes={"/weights": weights_vol, "/results": results_vol},
    timeout=TIMEOUT_MIN["full"] * 60,
)
def spec_run(
    prompts_jsonl: str, extra: list[str], tag: str, script: str = "spec"
) -> str:
    import subprocess

    Path("/tmp/prompts.jsonl").write_text(prompts_jsonl)
    out = Path("/results") / tag / f"{script}.json"
    cmd = ["python", f"/root/cohere_{script}.py", "--src", "/opt/cohere"]
    cmd += ["--lib", "/opt/cohere/build/libmk_release.so", "--checkpoint", CKPT]
    cmd += ["--prompts", "/tmp/prompts.jsonl", "--out", str(out), *extra]
    subprocess.run(cmd, check=True)
    results_vol.commit()
    return out.read_text()


@app.local_entrypoint()
def spec(
    limit: int = 2,
    ntok: int = 64,
    ks: str = "0,1,3,7",
    variants: str = "fixed",
    check_upstream: bool = False,
    temps: str = "0",
    seed: int = 0,
    plain_reps: int = 1,
    timeout_min: int = 0,
):
    name = f"spec_{variants.replace(',', '-')}_k{ks.replace(',', '')}_l{limit}_n{ntok}"
    if temps != "0":
        name += "_T" + temps.replace(",", "-") + (f"_s{seed}" if seed else "")
    if plain_reps == 2:
        name += "_pr2"
    tag = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
    print(f"run tag {tag}: modal volume get mkparity-cohere-results {tag} <dir>")
    extra = ["--limit", str(limit), "--ntok", str(ntok), "--ks", ks]
    extra += ["--variants", variants] + (["--check-upstream"] if check_upstream else [])
    extra += ["--temps", temps, "--seed", str(seed), "--plain-reps", str(plain_reps)]
    fn = spec_run.with_options(
        timeout=(timeout_min or TIMEOUT_MIN["check" if limit <= 2 else "full"]) * 60
    )
    res = fn.remote(
        (REPO / "data" / "prompts" / "eval64.jsonl").read_text(), extra, tag
    )
    gpu = json.loads(res)["meta"]["gpu"].replace(" ", "_")
    out = REPO / "results" / "cohere" / gpu / name
    if out.exists():
        out = out.with_name(f"{name}__{tag.split('-')[0]}")
    out.mkdir(parents=True)
    (out / "spec.json").write_text(res)
    (out / "env.json").write_text(
        json.dumps({"cohere_commit": COHERE_COMMIT, "tag": tag})
    )
    for r in json.loads(res)["results"]:
        print(r["variant"], r["prompt_id"], r["vs_plain"], r.get("upstream_vs_plain"))
    print(f"saved {out}")


@app.local_entrypoint()
def xbatch(
    probes: int = 8,
    batches: str = "2,8",
    variants: str = "split1,fixed",
    reps: int = 2,
    sets: int = 4,
    ntok: int = 64,
    timeout_min: int = 30,
):
    name = (
        f"xbatch_{variants.replace(',', '-')}_bs{batches.replace(',', '')}"
        f"_p{probes}_s{sets}_n{ntok}"
    )
    tag = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
    print(f"run tag {tag}: modal volume get mkparity-cohere-results {tag} <dir>")
    extra = ["--probes", str(probes), "--batches", batches, "--variants", variants]
    extra += ["--reps", str(reps), "--sets", str(sets), "--ntok", str(ntok)]
    res = spec_run.with_options(timeout=timeout_min * 60).remote(
        (REPO / "data" / "prompts" / "eval64.jsonl").read_text(), extra, tag, "xbatch"
    )
    gpu = json.loads(res)["meta"]["gpu"].replace(" ", "_")
    out = REPO / "results" / "cohere" / gpu / name
    if out.exists():
        out = out.with_name(f"{name}__{tag.split('-')[0]}")
    out.mkdir(parents=True)
    (out / "xbatch.json").write_text(res)
    (out / "env.json").write_text(
        json.dumps({"cohere_commit": COHERE_COMMIT, "tag": tag})
    )
    for r in json.loads(res)["results"]:
        keys = ("same_equal", "content_equal", "length_equal", "alone_equal")
        print(r["variant"], r["batch"], r["probe"], *(r[k] for k in keys))
    print(f"saved {out}")


@app.local_entrypoint()
def router(ids: str = "p01_mt_bench,p30_qa,p04_mt_bench,p03_mt_bench"):
    tag = time.strftime("%Y%m%d-%H%M%S") + "-router"
    print(f"run tag {tag}: modal volume get mkparity-cohere-results {tag} <dir>")
    res = router_diag.remote(
        (REPO / "data" / "prompts" / "eval64.jsonl").read_text(), ids.split(","), tag
    )
    out = (
        REPO
        / "results"
        / "cohere"
        / "NVIDIA_H100_80GB_HBM3"
        / f"router__{tag.split('-router')[0]}"
    )
    out.mkdir(parents=True)
    (out / "router.json").write_text(res)
    for r in json.loads(res)["results"]:
        print(json.dumps(r["summary"]))
    print(f"saved {out}")


@app.local_entrypoint()
def download():
    print(fetch_weights.remote())


@app.local_entrypoint()
def main(
    limit: int = 2,
    reps: int = 3,
    ntok: int = 64,
    bs: int = 1,
    variant: str = "stock",
    verify: bool = False,
):
    prompts = REPO / "data" / "prompts" / "eval64.jsonl"
    if not prompts.exists():
        raise SystemExit("run `python scripts/build_prompts.py` first")
    name = f"{variant}_bs{bs}_l{limit}_r{reps}_n{ntok}" + ("_v" if verify else "")
    tag = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
    print(f"run tag {tag}: modal volume get mkparity-cohere-results {tag} <dir>")
    extra = [
        "--limit",
        str(limit),
        "--reps",
        str(reps),
        "--ntok",
        str(ntok),
        "--bs",
        str(bs),
    ]
    extra += ["--variant", variant] + (["--verify"] if verify else [])
    fn = run.with_options(timeout=TIMEOUT_MIN["check" if limit <= 2 else "full"] * 60)
    res = fn.remote(prompts.read_text(), extra, tag)
    gpu = json.loads(res["run"])["meta"]["gpu"].replace(" ", "_")
    out = REPO / "results" / "cohere" / gpu / name
    if out.exists():
        out = out.with_name(f"{name}__{tag.split('-')[0]}")
    out.mkdir(parents=True)
    (out / "run.json").write_text(res["run"])
    (out / "env.json").write_text(
        json.dumps(
            {
                "nvidia_smi": res["nvidia_smi"],
                "cohere_commit": res["cohere_commit"],
                "tag": tag,
            }
        )
    )
    for r in json.loads(res["run"])["results"]:
        print(
            r["prompt_id"],
            r["vs_r0"],
            r.get("verify", {}).get("agree"),
            r.get("verify", {}).get("n"),
        )
    print(f"saved {out}")
