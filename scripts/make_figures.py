"""Build the figures in docs/figures from the committed results.

  uv run --no-project --with matplotlib python scripts/make_figures.py

1. margins.png      fp32 top-2 margin at each first divergence (results/margins and the
                    Cohere verify margins): rounding near-ties vs faults.
2. determinism.png  share of relaunches whose every per-step logit hash equals run 0,
                    Hazy and Cohere, stock and fixed (results/hazy, results/cohere).
3. parity_cost.png  exact match with plain decoding vs ms/token for MPK speculative decoding,
                    row-invariant verify, and row-invariant verify with lowest-index argmax ties
                    (docs/findings.md, section 4).
4. cohere_batch_temp.png
                    Cohere: does row 0's output change with the other rows' prompts
                    (xbatch_*), and how often do two runs give the same text at each
                    sampling temperature (spec_*_T*).
"""

from __future__ import annotations

import json
import statistics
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


COHERE = RES / "cohere/NVIDIA_H100_80GB_HBM3"


def fig_cohere_batch_temp() -> None:
    xb = json.loads(
        (COHERE / "xbatch_stock-split1-fixed_bs28_p16_s6_n64/xbatch.json").read_text()
    )
    groups = [
        "other rows: different\ncontent, same lengths",
        "other rows: other lengths,\nlongest row under 1K",
        "other rows: one row\npast 1K tokens",
    ]
    tally = {v: [[0, 0] for _ in groups] for v in ("split1", "fixed")}
    for r in xb["results"]:
        if r["variant"] not in tally:
            continue
        ref = r["trials"][0]["hashes"]
        for t in r["trials"]:
            if t["kind"] == "same":
                continue
            g = 0 if t["kind"] == "content" else 1 if max(t["buckets"]) <= 1024 else 2
            tally[r["variant"]][g][0] += t["hashes"] == ref
            tally[r["variant"]][g][1] += 1

    sp = json.loads(
        (
            COHERE / "spec_stock-split1-fixed_k03_l32_n256_T0-0.3-0.7-1_pr2/spec.json"
        ).read_text()
    )
    temps = sp["meta"]["temps"]
    curves = {
        ("stock", "0r1"): "stock: run vs rerun",
        ("fixed", "0r1"): "fixed tiling: run vs rerun",
        ("fixed", "3"): "fixed tiling: speculative (k = 3) vs plain",
    }
    same = {c: [] for c in curves}
    for c in curves:
        for T in temps:
            vs = [
                r["vs_plain"][c[1]]["tokens_equal"]
                for r in sp["results"]
                if r["variant"] == c[0] and r["temperature"] == T
            ]
            same[c].append(100 * sum(vs) / len(vs))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=[1.25, 1])
    w = 0.36
    for j, (v, color, name) in enumerate(
        [("split1", ORANGE, "stock attention policy (split1)"),
         ("fixed", BLUE, "fixed tiling")]
    ):  # fmt: skip
        xs = [i + (j - 0.5) * w for i in range(len(groups))]
        pct = [100 * e / n for e, n in tally[v]]
        a.bar(xs, [max(x, 1) for x in pct], w * 0.92, color=color, label=name)
        for x, (e, n) in zip(xs, tally[v]):
            a.text(x, 100 * e / n + 2, f"{e}/{n}", ha="center", fontsize=8, color=INK2)
    a.set_xticks(range(len(groups)), groups, fontsize=8.5)
    a.set_ylim(0, 118)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_ylabel("row 0 logits bit-identical (%)")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2,
             bbox_to_anchor=(1, 1.02))  # fmt: skip
    a.set_title(
        "Other rows' length leaks into row 0, their content does not", loc="left"
    )

    styles = {
        ("stock", "0r1"): (ORANGE, "o", "-"),
        ("fixed", "0r1"): (BLUE, "s", "-"),
        ("fixed", "3"): (AQUA, "D", "--"),
    }
    for c, label in curves.items():
        color, m, ls = styles[c]
        b.plot(temps, same[c], color=color, marker=m, ms=7, lw=2, ls=ls, label=label)
    b.set_xticks(temps, [f"{t:g}" for t in temps])
    b.set_xlabel("sampling temperature (seeded Gumbel-max; 0 = greedy)")
    b.set_ylim(0, 112)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_ylabel("generations with identical text (%)")
    b.legend(loc="center right", frameon=False, fontsize=8.5)
    b.set_title("Temperature does not change how often runs agree", loc="left")
    fig.tight_layout(w_pad=3)
    save(fig, "cohere_batch_temp.png")


if __name__ == "__main__":
    fig_margins()
    fig_determinism()
    fig_parity_cost()
    fig_cohere_batch_temp()
