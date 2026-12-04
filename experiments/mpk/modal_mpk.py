"""Run the MPK study on a Modal H100 (Hopper, sm_90a) with the same runner as ROAR.

Two images, one per mirage build, each in its own environment as on ROAR:
  ed771bd  the pinned commit; on Hopper only plain decode is expected to work
  3b0132d  the E1 build, where prompt-lookup spec decode still runs end to end

The Ampere-only patches are not applied: experiments/mpk/patches touches only the
Ampere task header, and patches-3b0132d only adds -lstdc++fs for GCC 8, while this
image uses GCC 13. The ed771bd image applies experiments/mpk/patches-hopper, which
fixes a template-marker count in the Hopper attention codegen that aborts every launch.
The 3b0132d image applies experiments/mpk/patches-3b0132d-ablation, opt-in ablations
that change nothing unless their define is set (spec_never_accept). Qwen3 is public, so no Hugging Face token reaches Modal.

  modal run experiments/mpk/modal_mpk.py --build 3b0132d --profile smoke --dest <dir>
  modal run experiments/mpk/modal_mpk.py --build 3b0132d --profile full --limit 32 \\
      --arms ns:ns_rep:spec_k3:spec_k5 --dest <dir>
  modal run experiments/mpk/modal_mpk.py --build ed771bd --profile full --limit 32 \\
      --arms ns:ns_rep --dest <dir>

Each function has a hard timeout, which caps its H100 spend. Results come back to
<dest>/<results root>/<gpu>/<model>/<arm>/, matching the ROAR trees. Each run also
saves them to the mkparity-mpk-results volume under its run tag, so a run started
with `modal run --detach` keeps them if the local client dies:
  modal volume get mkparity-mpk-results <tag> <dir>
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Only the local side reads repo files; in the container this module sits at /root.
REPO = HERE.parents[1] if modal.is_local() else Path("/root/repo")
BUILDS = {
    "ed771bd": dict(commit="ed771bda1b1143e660eb36d0f82e6e24e9df7b9c", root="mpk", patches="patches-hopper"),
    "3b0132d": dict(commit="3b0132d3831cbc1d8684892b1bd7b37a8a64a7d3", root="mpk_3b0132d", patches="patches-3b0132d-ablation"),
}
# "!" stops Modal from upgrading the request to an H200, so every run is the same GPU.
GPU = "H100!"
TIMEOUT_MIN = {"smoke": 20, "ed771bd": 40, "3b0132d": 120}
IMAGE_ENV = {
    "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "MIRAGE_ROOT": "/opt/mirage", "MIRAGE_HOME": "/opt/mirage", "HF_HOME": "/cache/hf", "MAX_JOBS": "16",
}


def mirage_image(commit: str, patches: str | None) -> modal.Image:
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
        .apt_install("git", "build-essential", "curl", "pkg-config", "libssl-dev")
        .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
        .env(IMAGE_ENV)
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("pip", "setuptools", "wheel", "cmake>=3.24", "cython>=0.28", "ninja")
        .run_commands(
            "git clone https://github.com/mirage-project/mirage /opt/mirage",
            f"cd /opt/mirage && git checkout {commit} && git submodule update --init --recursive",
        )
    )
    if patches:
        image = image.add_local_dir(str(REPO / "experiments" / "mpk" / patches), "/opt/patches", copy=True) \
            .run_commands("cd /opt/mirage && git apply /opt/patches/*.patch")
    return (
        image.run_commands(
            "cd /opt/mirage && grep -v '^torch' requirements.txt | sed 's/^cuda-python$/cuda-python<13/' "
            "> /tmp/reqs.txt && pip install -r /tmp/reqs.txt",
            "cd /opt/mirage && pip install -e . -v --no-build-isolation --no-deps",
        )
        .add_local_dir(str(REPO / "experiments" / "mpk"), "/root/repo/experiments/mpk",
                       ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(REPO / "src"), "/root/repo/src", ignore=["__pycache__", "*.pyc"])
        .add_local_file(str(REPO / "data" / "prompts" / "eval64.jsonl"), "/root/repo/data/prompts/eval64.jsonl")
    )


app = modal.App("mkparity-mpk-hopper")
hf_cache = modal.Volume.from_name("mkparity-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("mkparity-mpk-results", create_if_missing=True)
VOLUMES = {"/cache": hf_cache, "/results": results_vol}
images = {name: mirage_image(b["commit"], b["patches"]) for name, b in BUILDS.items()}


def _run(build: str, profile: str, arms: str, limit: int, model: str, tag: str) -> dict:
    import subprocess
    import sys

    out = Path("/tmp/out") / BUILDS[build]["root"]
    cmd = [sys.executable, "/root/repo/experiments/mpk/run_mpk.py", "--mirage-root", "/opt/mirage",
           "--model", model, "--profile", profile, "--out", str(out), "--timeout", "900",
           "--prompts", "/root/repo/data/prompts/eval64.jsonl"]
    if arms:
        cmd += ["--arms", arms]
    if limit:
        cmd += ["--limit", str(limit)]
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    rc = subprocess.run(cmd, cwd="/root/repo").returncode
    hf_cache.commit()
    files = {}
    for p in out.rglob("*"):
        if p.is_file() and "_kernels" not in p.parts and not p.name.startswith("task_graph") \
                and p.suffix in (".json", ".log") and not p.name.endswith(".demo.json"):
            files[str(p.relative_to(out.parent))] = p.read_text(errors="replace")
    saved = Path("/results") / tag
    for rel, text in files.items():
        (saved / rel).parent.mkdir(parents=True, exist_ok=True)
        (saved / rel).write_text(text)
    (saved / "nvidia_smi.txt").write_text(f"{smi}\nrunner rc={rc}\n")
    results_vol.commit()
    return dict(returncode=rc, nvidia_smi=smi, files=files)


@app.function(image=images["ed771bd"], gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT_MIN["ed771bd"] * 60)
def run_ed771bd(profile: str, arms: str, limit: int, model: str, tag: str) -> dict:
    return _run("ed771bd", profile, arms, limit, model, tag)


@app.function(image=images["3b0132d"], gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT_MIN["3b0132d"] * 60)
def run_3b0132d(profile: str, arms: str, limit: int, model: str, tag: str) -> dict:
    return _run("3b0132d", profile, arms, limit, model, tag)


@app.local_entrypoint()
def main(build: str, dest: str, profile: str = "smoke", arms: str = "", limit: int = 0,
         model: str = "Qwen/Qwen3-1.7B"):
    fn = {"ed771bd": run_ed771bd, "3b0132d": run_3b0132d}[build]
    if profile == "smoke":
        fn = fn.with_options(timeout=TIMEOUT_MIN["smoke"] * 60)
    import time

    tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{build}-{profile}"
    print(f"run tag {tag}: modal volume get mkparity-mpk-results {tag} <dir>")
    res = fn.remote(profile, arms, limit, model, tag)
    root = Path(dest) / ("results" if profile != "smoke" else "results_smoke")
    for rel, text in res["files"].items():
        if profile == "smoke":
            rel = rel.replace(BUILDS[build]["root"], BUILDS[build]["root"] + "_smoke", 1)
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    print(f"gpu: {res['nvidia_smi']}  runner rc={res['returncode']}  saved {len(res['files'])} files under {root}")
