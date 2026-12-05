"""Build the figures in docs/figures from the committed results.

  uv run --no-project --with matplotlib python scripts/make_figures.py

1. margins.png      fp32 top-2 margin at each first divergence (results/margins and the
                    Cohere verify margins): rounding near-ties vs faults.
2. determinism.png  share of relaunches whose every per-step logit hash equals run 0,
                    Hazy and Cohere, stock and fixed (results/hazy, results/cohere).
3. parity_cost.png  exact match with plain decoding vs ms/token for MPK speculative decoding,
                    row-invariant verify, and row-invariant verify with lowest-index argmax ties
                    (docs/findings.md, section 4).
4. timeline.png     commits per day with the project's milestones (git history).
"""

from __future__ import annotations

import json
import statistics
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})  # fmt: skip


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote docs/figures/{name}")


def margins_from(pattern: str) -> list[float]:
    out = []
    for f in sorted((RES / "margins").glob(pattern)):
        for r in json.loads(f.read_text())["rows"]:
            if (
                r.get("first_divergence") is not None
                and r.get("fp32_top2_margin") is not None
            ):
                out.append(float(r["fp32_top2_margin"]))
    return out


def cohere_divergence_margins() -> list[float]:
    run = RES / "cohere/NVIDIA_H100_80GB_HBM3/stock_bs1_l32_r5_n256_v/run.json"
    out = []
    for r in json.loads(run.read_text())["results"]:
        m = r["verify"]["margins"]
        out += [
            m[v["first_diff"]]
            for v in r["vs_r0"]
            if v["first_diff"] is not None and v["first_diff"] < len(m)
        ]
    return out


def fig_margins() -> None:
    groups = [
        ("Hazy, relaunch vs relaunch (H100)", margins_from("hazy__*")),
        ("Cohere, relaunch vs relaunch (H100)", cohere_divergence_margins()),
        ("MPK after the lm_head fix: tiling, batch rows, A40 vs A100", margins_from("lmfix__*__ns_vs_[BTs]*")
         + margins_from("lmfix__Qwen3-1.7B__ns__A40_vs_A100.json")),
        ("MPK older build, speculative vs plain decoding (two bugs included)", margins_from("3b0132d__A100__*ns_vs_spec_k[135].json")),
        ("MPK pinned build, A40 vs A100, before the lm_head fix", margins_from("ed771bd__Qwen3-1.7B__ns__A40_vs_A100.json")),
        ("MPK pinned build, A100 relaunch vs relaunch, before the fix", margins_from("ed771bd__A100__*ns_rep*")),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.axvspan(1e-3, 1.0, color=BLUE, alpha=0.06, lw=0)
    ax.text(
        0.0013,
        len(groups) - 0.45,
        "rounding near-ties (< 1 logit)",
        color=INK2,
        fontsize=8.5,
        va="bottom",
    )
    ax.text(1.15, len(groups) - 0.45, "faults", color=INK2, fontsize=8.5, va="bottom")
    for i, (label, vals) in enumerate(groups):
        y = len(groups) - 1 - i
        n = len(vals)
        jitter = [((k * 0.618) % 1 - 0.5) * 0.5 for k in range(n)]
        xs = [max(v, 1.2e-3) for v in vals]
        ax.scatter(xs, [y + j for j in jitter], s=14, color=BLUE, alpha=0.55, lw=0)
        med = statistics.median(vals)
        ax.plot(
            [med, med], [y - 0.32, y + 0.32], color=INK, lw=2, solid_capstyle="round"
        )
        ax.text(
            60, y, f"n = {n}, median {med:.2f}", va="center", fontsize=8.5, color=INK2
        )
    ax.set_yticks(range(len(groups)), [g[0] for g in reversed(groups)])
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 600)
    ax.set_ylim(-0.6, len(groups) - 0.1)
    ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel(
        "fp32 top-2 logit margin at the first differing token (log scale; black tick = median)"
    )
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Divergences from rounding sit on near-ties; bugs show margins of several logits",
        loc="left",
    )
    save(fig, "margins.png")


def hazy_identical(run_dir: str) -> tuple[int, int, float]:
    d = RES / "hazy/NVIDIA_H100_80GB_HBM3" / run_dir
    recs = {}
    secs = []
    for f in d.glob("mk__*.json"):
        r = json.loads(f.read_text())
        recs[(r["prompt_id"], int(r["rep"]))] = r["logit_hashes"]
        secs.append(float(r["seconds"]))
    same = total = 0
    for (pid, rep), h in recs.items():
        if rep == 0:
            continue
        total += 1
        same += h == recs[(pid, 0)]
    return same, total, statistics.median(secs)


def cohere_identical(run_dir: str) -> tuple[int, int, float]:
    d = json.loads(
        (RES / "cohere/NVIDIA_H100_80GB_HBM3" / run_dir / "run.json").read_text()
    )["results"]
    vs = [v for r in d for v in r["vs_r0"]]
    tp = statistics.median(x["tpot_ms"] for r in d for x in r["reps"])
    return sum(v["hashes_equal"] for v in vs), len(vs), tp


def fig_determinism() -> None:
    rows = []
    for label, run in [
        ("Hazy, stock (bf16 combine, arrival order, no fences)", "e3_l32_r20_n256"),
        ("Hazy, fixed-order fp32 combine only", "e3_m1_l32_r3_n256"),
        ("Hazy, fixed-order combine + release/acquire fences", "e3_m1rf_l32_r5_n256"),
    ]:
        s, t, sec = hazy_identical(run)
        rows.append((label, s, t, f"{sec * 1000 / 256:.2f} ms/token"))
    for label, run in [
        ("Cohere, stock (split-K 4 bf16 combines)", "stock_bs1_l32_r5_n256_v"),
        ("Cohere, split-K 1 for O-proj and router", "split1_bs1_l32_r5_n256"),
    ]:
        s, t, tp = cohere_identical(run)
        rows.append((label, s, t, f"{tp:.2f} ms/token"))
    fig, ax = plt.subplots(figsize=(9, 3.0))
    for i, (label, s, t, cost) in enumerate(rows):
        y = len(rows) - 1 - i
        pct = 100 * s / t
        ax.barh(y, max(pct, 0.4), height=0.55, color=BLUE if pct > 99 else ORANGE)
        ax.text(
            min(pct, 100) + 1.5,
            y,
            f"{s}/{t} relaunches   {cost}",
            va="center",
            fontsize=8.5,
            color=INK2,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("relaunches whose every per-step logit hash equals run 0 (%)")
    ax.grid(axis="y", visible=False)
    ax.axhline(1.5, color=INK2, lw=0.6)
    ax.set_title(
        "Fixing the reduction order makes decode bitwise reproducible", loc="left"
    )
    save(fig, "determinism.png")


# docs/findings.md, section 4: exact match with plain decoding out of 64
# prompts, and median ms/token. With lowest-index ties, the reference is plain decoding
# with the same tie rule.
PARITY = {
    "Qwen3-1.7B": {
        "plain": 5.36,
        "speculative decoding": [(3, 2, 4.29)],
        "row-invariant verify": [(1, 27, 5.03), (3, 22, 5.62), (5, 23, 6.92)],
        "row-invariant verify + lowest-index ties": [
            (1, 64, 5.04),
            (3, 64, 5.69),
            (5, 64, 7.19),
        ],
    },
    "Qwen3-0.6B": {
        "plain": 3.60,
        "speculative decoding": [(3, 0, 2.69)],
        "row-invariant verify": [(1, 21, 3.36), (3, 10, 3.74), (5, 9, 4.39)],
        "row-invariant verify + lowest-index ties": [
            (1, 64, 3.42),
            (3, 64, 3.89),
            (5, 64, 4.25),
        ],
    },
}


def fig_parity_cost() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    colors = {
        "speculative decoding": ORANGE,
        "row-invariant verify": AQUA,
        "row-invariant verify + lowest-index ties": BLUE,
    }
    for ax, (model, d) in zip(axes, PARITY.items()):
        ax.axvline(d["plain"], color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.text(d["plain"], 103, " plain decode", fontsize=8, color=INK2, va="bottom")
        for arm, pts in d.items():
            if arm == "plain":
                continue
            xs = [p[2] for p in pts]
            ys = [100 * p[1] / 64 for p in pts]
            if len(pts) > 1:
                ax.plot(xs, ys, color=colors[arm], lw=2, alpha=0.5)
            ax.scatter(
                xs,
                ys,
                s=46,
                color=colors[arm],
                edgecolor=SURFACE,
                lw=1.5,
                zorder=3,
                label=arm,
            )
            for k, n, x in pts:
                y = 100 * n / 64
                ax.annotate(
                    f"k={k}",
                    (x, y),
                    xytext=(4, -11),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=INK2,
                )
        ax.set_title(model, loc="left", fontsize=10)
        ax.set_xlabel("median ms/token (A100)")
        ax.set_ylim(-8, 112)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.04 * (hi - lo))
    axes[0].set_ylabel("token-identical to plain decode (% of 64)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8.5,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        "Exact verify/decode parity is reachable, but past k = 1 it costs more than speculation saves",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "parity_cost.png")


# The last research commit in the lab history: the timeline counts commits as they were made.
RESEARCH_HEAD = "lab/2026-12-05-cohere"

MILESTONES = [
    # (date, label, label baseline in commits; a leader line is drawn when it floats above the bar)
    ("2026-11-24", "scaffold", 2),
    ("2026-11-26", "runbook", 6),
    ("2026-11-29", "first GPU runs", 26.5),
    ("2026-11-30", "spec vs plain, H100", 31),
    ("2026-12-01", "MPK Ampere fixes", 14),
    ("2026-12-03", "parity fix, Hazy fix", 7.5),
    ("2026-12-04", "exact parity, filed upstream", 19),
    ("2026-12-05", "Cohere", 4.5),
]


def fig_timeline() -> None:
    log = subprocess.run(
        [
            "git",
            "log",
            "--first-parent",
            "--format=%ad",
            "--date=short",
            RESEARCH_HEAD,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    counts = Counter(log)
    first, last = date.fromisoformat(min(counts)), date.fromisoformat("2026-12-05")
    days = [date.fromordinal(o) for o in range(first.toordinal(), last.toordinal() + 1)]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    xs = list(range(len(days)))
    ax.bar(xs, [counts.get(d.isoformat(), 0) for d in days], width=0.6, color=BLUE)
    top = max(counts.values())
    for d, label, y in MILESTONES:
        x = days.index(date.fromisoformat(d))
        h = counts.get(d, 0)
        ax.annotate(
            label,
            (x, h),
            xytext=(x, y),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
            arrowprops={
                "arrowstyle": "-",
                "color": INK2,
                "lw": 0.5,
                "shrinkA": 0,
                "shrinkB": 1,
            }
            if y > h + 2
            else None,
        )
    ax.set_xticks(xs, [d.strftime("%b %-d") for d in days], fontsize=8)
    ax.set_ylim(0, top * 1.42)
    ax.set_ylabel("commits")
    ax.grid(axis="x", visible=False)
    ax.set_title("Project timeline: commits per day and milestones", loc="left")
    save(fig, "timeline.png")


if __name__ == "__main__":
    fig_margins()
    fig_determinism()
    fig_parity_cost()
    fig_timeline()
