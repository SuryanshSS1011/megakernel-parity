"""Run E3 (Hazy run-to-run determinism) on a Modal H100.

One-time setup:
  pip install modal && modal token new
  bash scripts/modal_hf_secret.sh     # copies HF_TOKEN from .env into the Modal secret "huggingface"
  python scripts/build_prompts.py     # writes data/prompts/eval64.jsonl

The M1 mitigation (fixed-order fp32 combine for the down-projection) is --variant m1.
rf adds release/acquire fences on every global barrier handoff (patches/race_fix.patch,
RACE_FIX=1); fa combines the down-proj partials in fp32 with arrival-order atomics
(FP32_ATOMIC_COMBINE=1), which separates accumulation precision from summation order.
Variants: base, m1, cg, m1cg, rf, m1rf, fa, farf.

Cheap first run, about 5 GPU-minutes:
  modal run experiments/hazy/modal_app.py --limit 2 --reps 3 --ntok 64

Full E3, an estimated 20 to 40 GPU-minutes:
  modal run experiments/hazy/modal_app.py --limit 32 --reps 20 --ntok 256

The function timeout caps the H100 spend: 20 minutes for runs of up to 2 prompts,
50 minutes otherwise. Each run also saves its files to the mkparity-hazy-results
volume under a run tag, so a run started with `modal run --detach` keeps them if the
local client dies (`modal volume get mkparity-hazy-results <tag> <dir>`).

The image builds the megakernel with nvcc and needs no GPU. Image builds are
billed as CPU time, and the GPU is only attached while hazy_repeat.py runs.
Results land in results/hazy/<gpu>/ on your machine.

Diagnostic (relaunches one decode step and hashes logits and every layer's K/V row,
about 2 GPU-minutes; output goes to results/hazy/<gpu>/diag_<variant>_p<i>.json):
  modal run experiments/hazy/modal_app.py::diag --variant m1
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

HAZY_COMMIT = "7309cec801537b61fea3b50d7dfe454a6cde578e"
HERE = Path(__file__).resolve().parent
# Only the local side reads repo files; in the container this module sits at /root.
REPO = HERE.parents[1] if modal.is_local() else Path("/root")
TIMEOUT_MIN = {"check": 20, "full": 50}

VARIANTS = ("base", "m1", "cg", "m1cg", "rf", "m1rf", "fa", "farf")


def hazy_image(variant: str) -> modal.Image:
    """base: Hazy as pinned. m1: the H1 mitigation, experiments/hazy/patches/
    m1_fixed_order_combine.patch built with FIXED_ORDER_COMBINE=1 (down-proj partials go
    to an fp32 buffer and the last of the 4 reduction blocks adds them in index order).
    cg, m1cg: base or m1 built with -Xptxas -dlcm=cg, so plain global loads skip L1. The
    ops read hidden_states with ld.global (L1-cached) after spinning on a barrier, with no
    acquire fence, so an SM can read residual values left in its L1 by an earlier layer."""
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install("git", "build-essential", "python3-dev")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    )
    m1, rf, fa = variant.startswith("m1"), "rf" in variant, variant.startswith("fa")
    make_flags = (" FIXED_ORDER_COMBINE=1" if m1 else "") + (" FP32_ATOMIC_COMBINE=1" if fa else "") \
        + (" RACE_FIX=1" if rf else "")
    if m1 or rf or fa:
        image = image.add_local_dir(str(HERE / "patches"), "/opt/hazy_patches", copy=True)
    clone = [
        "git clone https://github.com/HazyResearch/Megakernels /opt/Megakernels",
        f"cd /opt/Megakernels && git checkout {HAZY_COMMIT} && git submodule update --init --recursive",
    ]
    # race_fix.patch is written on top of the M1 patch (fa reuses M1's buffer and
    # counters); both are opt-in, so only the make flags decide what is compiled.
    if m1 or rf or fa:
        clone.append("cd /opt/Megakernels && git apply /opt/hazy_patches/m1_fixed_order_combine.patch")
    if rf or fa:
        clone.append("cd /opt/Megakernels && git apply /opt/hazy_patches/race_fix.patch")
    return (
        image.run_commands(
            *clone,
            "cd /opt/Megakernels && pip install -e .",
            # -lcuda resolves against the driver stub at build time; the real
            # libcuda.so.1 is used at run time on the GPU host.
            "cd /opt/Megakernels/demos/low-latency-llama && "
            "LIBRARY_PATH=/usr/local/cuda/lib64/stubs "
            "THUNDERKITTENS_ROOT=/opt/Megakernels/ThunderKittens MEGAKERNELS_ROOT=/opt/Megakernels "
            f"PYTHON_VERSION=3.12 GPU=H100{make_flags} make"
            + (" NVCC='nvcc -Xptxas -dlcm=cg'" if variant.endswith("cg") else ""),
        )
        .env({"HF_HOME": "/cache/hf"})
        .add_local_file(str(HERE / "hazy_repeat.py"), "/root/hazy_repeat.py")
        .add_local_file(str(HERE / "hazy_diag.py"), "/root/hazy_diag.py")
    )


app = modal.App("mkparity-hazy")
hf_cache = modal.Volume.from_name("mkparity-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("mkparity-hazy-results", create_if_missing=True)
images = {v: hazy_image(v) for v in VARIANTS}
FN_OPTS = dict(gpu="H100!",  # "!" stops Modal from upgrading the request to an H200
               volumes={"/cache": hf_cache, "/results": results_vol},
               timeout=TIMEOUT_MIN["full"] * 60, secrets=[modal.Secret.from_name("huggingface")])


def _run(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    import subprocess

    Path("/tmp/prompts.jsonl").write_text(prompts_jsonl)
    env_info = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    subprocess.run(["python", "/root/hazy_repeat.py", "--hazy-root", "/opt/Megakernels",
                    "--model", model, "--prompts", "/tmp/prompts.jsonl", "--limit", str(limit),
                    "--reps", str(reps), "--ntok", str(ntok), "--out", "/tmp/out/e3.json"], check=True)
    hf_cache.commit()
    files = {p.name: p.read_text() for p in Path("/tmp/out/e3").glob("*.json")}
    saved = Path("/results") / tag
    saved.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (saved / name).write_text(text)
    (saved / "e3.json").write_text(Path("/tmp/out/e3.json").read_text())
    (saved / "nvidia_smi.txt").write_text(env_info + "\n")
    results_vol.commit()
    return dict(summary=Path("/tmp/out/e3.json").read_text(), files=files, nvidia_smi=env_info,
                hazy_commit=HAZY_COMMIT)


@app.function(image=images["base"], **FN_OPTS)
def run_e3(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.function(image=images["m1"], **FN_OPTS)
def run_e3_m1(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


def _diag(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    import subprocess

    Path("/tmp/prompts.jsonl").write_text(prompts_jsonl)
    subprocess.run(["python", "/root/hazy_diag.py", "--hazy-root", "/opt/Megakernels", "--model", model,
                    "--prompts", "/tmp/prompts.jsonl", "--prompt-index", str(prompt_index),
                    "--relaunch", str(relaunch), "--out", "/tmp/diag.json"], check=True)
    hf_cache.commit()
    return Path("/tmp/diag.json").read_text()


DIAG_OPTS = dict(FN_OPTS, timeout=TIMEOUT_MIN["check"] * 60)


@app.function(image=images["base"], **DIAG_OPTS)
def diag_base(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["m1"], **DIAG_OPTS)
def diag_m1(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["cg"], **DIAG_OPTS)
def diag_cg(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["m1cg"], **DIAG_OPTS)
def diag_m1cg(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["rf"], **DIAG_OPTS)
def diag_rf(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["rf"], **FN_OPTS)
def run_e3_rf(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.function(image=images["m1rf"], **DIAG_OPTS)
def diag_m1rf(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["m1rf"], **FN_OPTS)
def run_e3_m1rf(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.function(image=images["fa"], **DIAG_OPTS)
def diag_fa(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["fa"], **FN_OPTS)
def run_e3_fa(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.function(image=images["farf"], **DIAG_OPTS)
def diag_farf(prompts_jsonl: str, prompt_index: int, relaunch: int, model: str) -> str:
    return _diag(prompts_jsonl, prompt_index, relaunch, model)


@app.function(image=images["farf"], **FN_OPTS)
def run_e3_farf(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.local_entrypoint()
def diag(variant: str = "base", prompt_index: int = 0, relaunch: int = 10,
         model: str = "meta-llama/Llama-3.2-1B-Instruct"):
    fn = {"base": diag_base, "m1": diag_m1, "cg": diag_cg, "m1cg": diag_m1cg, "rf": diag_rf,
          "m1rf": diag_m1rf, "fa": diag_fa, "farf": diag_farf}[variant]
    res = fn.remote((REPO / "data" / "prompts" / "eval64.jsonl").read_text(), prompt_index, relaunch, model)
    out_dir = REPO / "results" / "hazy" / "NVIDIA_H100_80GB_HBM3"
    out = out_dir / f"diag_{variant}_p{prompt_index}.json"
    if out.exists():
        import time

        out = out.with_name(f"{out.stem}__{time.strftime('%Y%m%d-%H%M%S')}.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(res)
    print({k: v for k, v in json.loads(res).items() if k != "rows"})
    print(f"saved {out}")


@app.function(image=images["cg"], **FN_OPTS)
def run_e3_cg(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.function(image=images["m1cg"], **FN_OPTS)
def run_e3_m1cg(prompts_jsonl: str, limit: int, reps: int, ntok: int, model: str, tag: str) -> dict:
    return _run(prompts_jsonl, limit, reps, ntok, model, tag)


@app.local_entrypoint()
def main(limit: int = 2, reps: int = 3, ntok: int = 64, model: str = "meta-llama/Llama-3.2-1B-Instruct",
         variant: str = "base"):
    prompts = REPO / "data" / "prompts" / "eval64.jsonl"
    if not prompts.exists():
        raise SystemExit("run `python scripts/build_prompts.py` first")
    if variant not in VARIANTS:
        raise SystemExit(f"--variant must be one of {VARIANTS}")
    import time

    name = ("e3" if variant == "base" else f"e3_{variant}") + f"_l{limit}_r{reps}_n{ntok}"
    tag = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
    print(f"run tag {tag}: modal volume get mkparity-hazy-results {tag} <dir>")
    fn = {"base": run_e3, "m1": run_e3_m1, "cg": run_e3_cg, "m1cg": run_e3_m1cg, "rf": run_e3_rf,
          "m1rf": run_e3_m1rf, "fa": run_e3_fa, "farf": run_e3_farf}[variant]
    fn = fn.with_options(timeout=TIMEOUT_MIN["check" if limit <= 2 else "full"] * 60)
    res = fn.remote(prompts.read_text(), limit, reps, ntok, model, tag)
    gpu = json.loads(res["summary"])["gpu"]["name"].replace(" ", "_")
    out = REPO / "results" / "hazy" / gpu / name
    if out.exists():
        out = out.with_name(f"{name}__{tag.split('-e3')[0]}")
    out.mkdir(parents=True)
    for n, text in res["files"].items():
        (out / n).write_text(text)
    (out / "summary.json").write_text(json.dumps(dict(json.loads(res["summary"]), nvidia_smi=res["nvidia_smi"],
                                                      hazy_commit=res["hazy_commit"], variant=variant), indent=1))
    print(f"saved {len(res['files'])} runs to {out}")
