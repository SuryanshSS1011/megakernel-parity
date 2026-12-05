"""Is each 3b0132d linear task row-invariant? Row 0's output bits across batch sizes.

Runs the five linear tasks of the Qwen3-1.7B and Qwen3-0.6B decode graphs (qkv, gate/up
and lm_head norm_linear, o-proj linear, down silu_mul_linear) as single tasks with the
template parameters MPK generates, at batch sizes 1..8, through
experiments/mpk/row_invariance/rowinv.cu. Row 0's input is fixed; the other rows are
either random ("mixed") or copies of row 0 ("identical", like identical requests). A
task is row-invariant if row 0's output is bit-identical to batch size 1 at every batch
size. Each launch is repeated to check that the task itself is deterministic.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
KINDS = {  # kind: (name, output size, reduction size, output stride, has norm)
    0: ("qkv norm_linear", 64, 2048, 4096, True),
    1: ("gate/up norm_linear", 128, 2048, 12288, True),
    2: ("lm_head norm_linear", 1600, 2048, 153600, True),
    3: ("o-proj linear", 64, 2048, 2048, False),
    4: ("down silu_mul_linear", 64, 6144, 2048, False),
    5: ("0.6B qkv norm_linear", 64, 1024, 4096, True),
    6: ("0.6B gate/up norm_linear", 64, 1024, 6144, True),
    7: ("0.6B lm_head norm_linear", 1600, 1024, 153600, True),
    8: ("0.6B o-proj linear", 64, 2048, 1024, False),
    9: ("0.6B down silu_mul_linear", 64, 3072, 1024, False),
}


def build(mirage_root: Path, build_dir: Path):
    tasks = mirage_root / "include/mirage/persistent_kernel/tasks"
    # current mirage keeps the sm_80 tasks under tasks/ampere and bfloat16.h under
    # tasks/common
    arch = [str(tasks / d) for d in ("ampere", "common") if (tasks / d).is_dir()]
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name="mkp_rowinv",
        sources=[str(HERE / "rowinv.cu")],
        extra_include_paths=[
            *arch,
            str(tasks),
            str(tasks / "speculative_decoding"),
            str(mirage_root / "include"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_80,code=sm_80",
            "-DMIRAGE_BACKEND_USE_CUDA",
            "-DMPK_TARGET_CC=80",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )


def check(ext, kind: int, mode: str, seed: int) -> dict:
    name, out, red, ostride, has_norm = KINDS[kind]
    g = torch.Generator(device="cuda").manual_seed(seed)
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    in_cols = red * 2 if kind in (4, 9) else red
    pool = torch.randn(8, in_cols, generator=g, **bf)
    w = torch.randn(red * ostride, generator=g, **bf) * 0.02
    aux = (
        (torch.randn(red, generator=g, **bf) * 0.1 + 1)
        if has_norm
        else torch.randn(8, ostride, generator=g, **bf)
    )
    row0_by_batch, all_rows_equal, repeat_equal = {}, {}, {}
    for b in range(1, 9):
        x = pool[:b].clone() if mode == "mixed" else pool[:1].repeat(b, 1)
        a = (
            aux
            if has_norm
            else aux[:b].clone()
            if mode == "mixed"
            else aux[:1].repeat(b, 1)
        )
        outs = []
        for _ in range(2):
            y = torch.zeros(b, ostride, **bf)
            ext.run(kind, b, x.contiguous(), a.contiguous(), w, y)
            outs.append(y[:, :out].clone())
        repeat_equal[b] = bool(torch.equal(outs[0], outs[1]))
        row0_by_batch[b] = outs[0][0]
        if mode == "identical":
            all_rows_equal[b] = bool(
                all(torch.equal(outs[0][i], outs[0][0]) for i in range(b))
            )
    ref = row0_by_batch[1].float()
    res = {
        "kind": name,
        "mode": mode,
        "output_size": out,
        "reduction_size": red,
        "rows": {},
    }
    for b in range(1, 9):
        d = (row0_by_batch[b].float() - ref).abs()
        res["rows"][b] = {
            "row0_equal_to_b1": bool(torch.equal(row0_by_batch[b], row0_by_batch[1])),
            "row0_max_abs_diff": float(d.max()),
            "row0_cols_differing": int((d > 0).sum()),
            "repeat_deterministic": repeat_equal[b],
        }
        if mode == "identical":
            res["rows"][b]["all_rows_equal_row0"] = all_rows_equal[b]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirage-root", required=True, type=Path)
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    ext = build(args.mirage_root, args.build_dir)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "mirage_root": str(args.mirage_root),
        "seed": args.seed,
        "checks": [
            check(ext, k, m, args.seed) for k in KINDS for m in ("mixed", "identical")
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for c in report["checks"]:
        bad = [b for b, r in c["rows"].items() if not r["row0_equal_to_b1"]]
        nondet = [b for b, r in c["rows"].items() if not r["repeat_deterministic"]]
        print(
            f"{c['kind']:22s} {c['mode']:9s} row0 differs from B=1 at B={bad or 'none'}"
            f"{'; nondeterministic at B=' + str(nondet) if nondet else ''}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
