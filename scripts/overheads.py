"""Latency cost of each fix, recomputed from the committed run records.

Reads only files under results/ and writes results/overheads.csv and
results/overheads.md. No GPU is needed.

Sources and metric:
  1. MPK, results/mpk_3b0132d/<GPU>/<model>/<arm>/*.json: latency_ms_per_token of
     records with returncode 0.
  2. Hazy, results/hazy/NVIDIA_H100_80GB_HBM3/<run>/mk__*.json: 1000 * seconds / 256
     of records with returncode 0.
  3. Cohere repeat runs, results/cohere/NVIDIA_H100_80GB_HBM3/<run>/run.json:
     tpot_ms of every element of "reps" (batch 1) or of "bs8" (batch 8, ms per
     decode step).
  4. Cohere speculative runs, spec_fixed-split1_k0137_l32_n256/spec.json:
     runs[k]["ms_per_token"] by variant and k.

A per-arm value is the median over all kept records. A comparison keeps only the
prompts present in both arms; its overhead is median(variant) / median(baseline) - 1
over those prompts' pooled records. The 95% interval is a prompt-level bootstrap
(random.Random(0), 4000 resamples): each resample draws len(prompts) prompt ids
with replacement from the sorted common prompts and recomputes the ratio of pooled
medians.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
H100 = "NVIDIA_H100_80GB_HBM3"
A100 = "NVIDIA_A100-PCIE-40GB"
HAZY_TOKENS = 256
SPEC_RUN = "spec_fixed-split1_k0137_l32_n256"

Arm = dict[str, list[float]]  # prompt id -> kept values


def pooled_median(arm: Arm, prompts: list[str]) -> float:
    return statistics.median(v for p in prompts for v in arm[p])


def median_ratio(base: Arm, var: Arm, prompts: list[str]) -> float:
    return pooled_median(var, prompts) / pooled_median(base, prompts)


def bootstrap_ci(
    base: Arm, var: Arm, prompts: list[str], resamples: int = 4000, seed: int = 0
) -> tuple[float, float]:
    rng = random.Random(seed)
    prompts = sorted(prompts)
    ratios = sorted(
        median_ratio(base, var, [rng.choice(prompts) for _ in prompts])
        for _ in range(resamples)
    )
    return ratios[int(0.025 * resamples)], ratios[int(0.975 * resamples)]


def compare(base: Arm, var: Arm, resamples: int = 4000) -> dict:
    prompts = sorted(set(base) & set(var))
    lo, hi = bootstrap_ci(base, var, prompts, resamples)
    return {
        "baseline_ms": pooled_median(base, prompts),
        "variant_ms": pooled_median(var, prompts),
        "overhead": median_ratio(base, var, prompts) - 1,
        "ci_lo": lo - 1,
        "ci_hi": hi - 1,
        "n_prompts": len(prompts),
    }


def arm_median(arm: Arm) -> float:
    return statistics.median(v for vs in arm.values() for v in vs)


def arm_count(arm: Arm) -> int:
    return sum(len(vs) for vs in arm.values())


def add(arm: Arm, prompt: str, value: float) -> None:
    arm.setdefault(prompt, []).append(value)


def load_mpk(results: Path) -> dict[tuple[str, str, str], tuple[Arm, Arm]]:
    """(gpu, model, arm) -> (latency_ms_per_token, kernel_seconds) by prompt."""
    arms: dict[tuple[str, str, str], tuple[Arm, Arm]] = {}
    for path in sorted(results.glob("mpk_3b0132d/*/*/*/*.json")):
        rec = json.loads(path.read_text())
        if rec.get("returncode") != 0 or rec.get("latency_ms_per_token") is None:
            continue
        key = (path.parents[2].name, path.parents[1].name, path.parent.name)
        lat, ks = arms.setdefault(key, ({}, {}))
        add(lat, rec["prompt_id"], float(rec["latency_ms_per_token"]))
        if rec.get("kernel_seconds") is not None:
            add(ks, rec["prompt_id"], float(rec["kernel_seconds"]))
    return arms


def load_hazy(results: Path) -> dict[str, Arm]:
    """run -> ms/token by prompt."""
    runs: dict[str, Arm] = {}
    for path in sorted(results.glob(f"hazy/{H100}/*/mk__*.json")):
        rec = json.loads(path.read_text())
        if rec.get("returncode") != 0:
            continue
        add(
            runs.setdefault(path.parent.name, {}),
            rec["prompt_id"],
            1000 * float(rec["seconds"]) / HAZY_TOKENS,
        )
    return runs


def load_cohere_repeat(results: Path) -> tuple[dict[str, Arm], dict[str, Arm]]:
    """run -> batch-1 tpot_ms by prompt, and run -> batch-8 tpot_ms by prompt."""
    bs1: dict[str, Arm] = {}
    bs8: dict[str, Arm] = {}
    for path in sorted(results.glob(f"cohere/{H100}/*/run.json")):
        run = path.parent.name
        for entry in json.loads(path.read_text())["results"]:
            for rep in entry.get("reps") or []:
                add(bs1.setdefault(run, {}), entry["prompt_id"], float(rep["tpot_ms"]))
            b8 = entry.get("bs8")
            for rep in [b8] if isinstance(b8, dict) else b8 or []:
                add(bs8.setdefault(run, {}), entry["prompt_id"], float(rep["tpot_ms"]))
    return bs1, bs8


def load_cohere_spec(results: Path) -> dict[tuple[str, str], Arm]:
    """(variant, k) -> ms/token by prompt."""
    arms: dict[tuple[str, str], Arm] = {}
    path = results / "cohere" / H100 / SPEC_RUN / "spec.json"
    for entry in json.loads(path.read_text())["results"]:
        for k, run in entry["runs"].items():
            add(
                arms.setdefault((entry["variant"], k), {}),
                entry["prompt_id"],
                float(run["ms_per_token"]),
            )
    return arms


def comparisons(results: Path, resamples: int = 4000):
    mpk = load_mpk(results)
    hazy = load_hazy(results)
    c1, c8 = load_cohere_repeat(results)
    spec = load_cohere_spec(results)
    rows = []

    def row(system, gpu, label, base, var, note=""):
        rows.append(
            {"system": system, "gpu": gpu, "comparison": label, "note": note}
            | compare(base, var, resamples)
        )

    for model, short in (
        ("Qwen_Qwen3-1.7B", "Qwen3-1.7B"),
        ("Qwen_Qwen3-0.6B", "Qwen3-0.6B"),
    ):
        lat = {
            arm: mpk[(A100, model, arm)][0]
            for (g, m, arm) in mpk
            if (g, m) == (A100, model)
        }
        for k in (1, 3, 5):
            row(
                "MPK",
                "A100",
                f"{short}, spec_k{k}_m2am vs spec_k{k}",
                lat[f"spec_k{k}"],
                lat[f"spec_k{k}_m2am"],
            )
        row("MPK", "A100", f"{short}, spec_k3 vs ns", lat["ns"], lat["spec_k3"])
    hb = hazy["e3_l32_r20_n256"]
    row(
        "Hazy",
        "H100",
        "e3_m1rf_l32_r5_n256 vs e3_l32_r20_n256",
        hb,
        hazy["e3_m1rf_l32_r5_n256"],
    )
    row(
        "Hazy",
        "H100",
        "e3_m1_l32_r3_n256 vs e3_l32_r20_n256",
        hb,
        hazy["e3_m1_l32_r3_n256"],
    )
    cb = c1["stock_bs1_l32_r5_n256_v"]
    row(
        "Cohere",
        "H100",
        "split1_bs1_l32_r5_n256 vs stock_bs1_l32_r5_n256_v",
        cb,
        c1["split1_bs1_l32_r5_n256"],
    )
    row(
        "Cohere",
        "H100",
        "fixed_bs8_l32_r2_n256 reps vs stock_bs1_l32_r5_n256_v",
        cb,
        c1["fixed_bs8_l32_r2_n256"],
    )
    row(
        "Cohere",
        "H100",
        "batch 8 per step, fixed_bs8_l32_r2_n256 vs stock_bs8_l32_r2_n256",
        c8["stock_bs8_l32_r2_n256"],
        c8["fixed_bs8_l32_r2_n256"],
        "one run per prompt; needs repeats",
    )
    for k in ("1", "3", "7"):
        row(
            "Cohere",
            "H100",
            f"spec fixed k={k} vs k=0",
            spec[("fixed", "0")],
            spec[("fixed", k)],
        )
    return rows, mpk, hazy, c1, c8, spec


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def write_markdown(path: Path, rows, mpk, hazy, c1, c8, spec, resamples: int) -> None:
    out = [
        "# Latency overheads",
        "",
        "Generated by `scripts/overheads.py` from the committed run records; do not edit by hand.",
        "",
        "## Method",
        "",
        (
            "Each arm's value is the median over all of its kept records (returncode 0). MPK uses "
            "latency_ms_per_token, Hazy uses 1000 × seconds / 256 from the mk__ records, and Cohere "
            'uses tpot_ms (batch 1 from "reps", batch 8 from "bs8" as ms per decode step) or the '
            "speculative driver's ms_per_token. A comparison keeps only the prompts present in both "
            "arms, and its overhead is the median of the variant's pooled records over the median of "
            "the baseline's, minus one. The 95% interval is a prompt-level bootstrap with "
            f"random.Random(0) and {resamples} resamples: each resample draws as many prompt ids as "
            "there are common prompts, with replacement, and recomputes the ratio of pooled medians."
        ),
        "",
        "## Comparisons",
        "",
        "| System | GPU | Comparison | Baseline ms | Variant ms | Overhead | 95% CI | n prompts |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['system']} | {r['gpu']} | {r['comparison']} | {r['baseline_ms']:.3f} | "
            f"{r['variant_ms']:.3f} | {pct(r['overhead'])} | {pct(r['ci_lo'])} to "
            f"{pct(r['ci_hi'])} | {r['n_prompts']} |"
        )
    out += [
        "",
        "## Per-arm medians",
        "",
        "### MPK (3b0132d), ms/token",
        "",
        "| GPU | Model | Arm | Median | Records |",
        "|---|---|---|---|---|",
    ]
    for (gpu, model, arm), (lat, _) in sorted(mpk.items()):
        out.append(
            f"| {gpu} | {model} | {arm} | {arm_median(lat):.2f} | {arm_count(lat)} |"
        )
    out += [
        "",
        "### Hazy (H100), seconds per 256-token run",
        "",
        "| Run | Median s | Median ms/token | Records |",
        "|---|---|---|---|",
    ]
    for run, arm in sorted(hazy.items()):
        m = arm_median(arm)
        out.append(
            f"| {run} | {m * HAZY_TOKENS / 1000:.3f} | {m:.3f} | {arm_count(arm)} |"
        )
    out += [
        "",
        "### Cohere (H100), batch 1, ms/token",
        "",
        "| Run | Median | Records |",
        "|---|---|---|",
    ]
    for run, arm in sorted(c1.items()):
        out.append(f"| {run} | {arm_median(arm):.2f} | {arm_count(arm)} |")
    out += [
        "",
        "### Cohere (H100), batch 8, ms per decode step",
        "",
        "| Run | Median | Records |",
        "|---|---|---|",
    ]
    for run, arm in sorted(c8.items()):
        out.append(f"| {run} | {arm_median(arm):.2f} | {arm_count(arm)} |")
    out += [
        "",
        f"### Cohere (H100), speculative ({SPEC_RUN}), ms/token",
        "",
        "| Variant | k | Median | Records |",
        "|---|---|---|---|",
    ]
    for (variant, k), arm in sorted(spec.items()):
        out.append(f"| {variant} | {k} | {arm_median(arm):.3f} | {arm_count(arm)} |")
    out += [
        "",
        "### MPK (3b0132d), kernel_seconds",
        "",
        (
            "kernel_seconds is the wall time of the demo's `mpk.compile()` call "
            "(experiments/mpk/patch_demo.py). At mirage 3b0132d that call generates the task "
            "graph and its CUDA source, compiles it with nvcc in a fresh temporary directory, "
            "loads the resulting module and runs its init function. Nothing is cached, so every "
            "record rebuilds the kernel, and the value is kernel build time plus a small runtime "
            "initialisation. Decode time is not included."
        ),
        "",
        "| GPU | Model | Arm | Median s | Records |",
        "|---|---|---|---|---|",
    ]
    for (gpu, model, arm), (_, ks) in sorted(mpk.items()):
        if ks:
            out.append(
                f"| {gpu} | {model} | {arm} | {arm_median(ks):.1f} | {arm_count(ks)} |"
            )
    out += [
        "",
        "## Caveats",
        "",
        (
            "1. Timing across sessions is not reliable to a few percent. The same Cohere split1 "
            "configuration timed 4.69 ms/token in one session (split1_bs1_l32_r5_n256) and 4.94 in "
            "another (the batch-1 reps of split1_bs8_l32_r2_n256), while stock gave 4.15 and 4.17. "
            "Comparisons within one run, such as the speculative k values against k = 0, are more "
            "trustworthy than comparisons between runs from different sessions."
        ),
        (
            "2. The Cohere batch-8 speedup of the fixed tiling over stock comes from one run per "
            "prompt and needs repeats before it is claimed. It is not reported as a result in "
            "docs/findings.md."
        ),
        "",
        "## Not measured",
        "",
        "1. Throughput above batch 8.",
        "2. GPU memory.",
        (
            "3. Each fix's cost on more than one GPU. MPK's costs were measured on the A100 only, "
            "and Hazy's and Cohere's on the H100 only."
        ),
        "4. Build time for Hazy and Cohere. Only MPK records hold it (kernel_seconds, above).",
        "",
    ]
    path.write_text("\n".join(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--resamples", type=int, default=4000)
    args = ap.parse_args()
    rows, mpk, hazy, c1, c8, spec = comparisons(args.results, args.resamples)
    fields = [
        "system",
        "gpu",
        "comparison",
        "baseline_ms",
        "variant_ms",
        "overhead",
        "ci_lo",
        "ci_hi",
        "n_prompts",
        "note",
    ]
    with (args.results / "overheads.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                    for k in fields
                }
            )
    write_markdown(
        args.results / "overheads.md", rows, mpk, hazy, c1, c8, spec, args.resamples
    )
    for r in rows:
        print(
            f"{r['system']:6} {r['comparison']:70} {r['baseline_ms']:7.3f} {r['variant_ms']:7.3f} "
            f"{pct(r['overhead'])} [{pct(r['ci_lo'])}, {pct(r['ci_hi'])}] n={r['n_prompts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
