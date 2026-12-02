"""Classify each divergence between two sets of runs as a near-tie or something larger.

For every prompt where side A and side B first emit different tokens, this script
replays A's shared prefix through a Hugging Face fp32 eager model and reports the
fp32 top-2 tokens and their logit margin at that position. A numerical divergence
should land on a small fp32 margin, with both branch tokens among the fp32 top
candidates. A large margin, or a branch token far down the fp32 ranking, points at a
logic bug rather than rounding.

The same forward pass gives the fp32 top-2 margin at every position the two sides
agreed on, so each divergence margin is also reported as a percentile of its own
prefix's margins: rounding divergences should sit in the lowest percentiles.

The sides can differ in arm, repetition or results directory, which covers arm pairs
on one GPU, cross-GPU pairs and run-to-run pairs:

  python experiments/margins/margin_at_divergence.py \\
      --runs results/mpk/NVIDIA_A40/Qwen_Qwen3-1.7B --a ns --b torch \\
      --model Qwen/Qwen3-1.7B --out results/margins/a40_q17_ns_vs_torch.json
  python experiments/margins/margin_at_divergence.py \\
      --runs results/mpk/NVIDIA_A40/Qwen_Qwen3-1.7B --runs-b results/mpk/NVIDIA_A100-PCIE-40GB/Qwen_Qwen3-1.7B \\
      --a ns --b ns --model Qwen/Qwen3-1.7B --out results/margins/q17_ns_a40_vs_a100.json

The prompt is rebuilt with the same chat template MPK's demo uses, and the token
count is checked against each run's recorded prompt_length.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mkparity.analysis import load_runs  # noqa: E402
from mkparity.bits import first_divergence  # noqa: E402

MPK_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def prompt_ids(tok, prompt: str, system: str | None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # the chat template already holds any BOS token, and both runners tokenize without adding another
    return tok([text], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()


def pick(runs: list[dict], arm: str, rep: int) -> dict[str, dict]:
    return {r["prompt_id"]: r for r in runs
            if r["arm"] == arm and r.get("rep", 0) == rep and r.get("returncode", 0) == 0}


def divergence_row(logits, f: int, ta: list[int], tb: list[int]) -> dict:
    """logits[i] predicts generated token i, for i = 0..f."""
    import torch

    top2 = torch.topk(logits, 2, dim=-1).values
    margins = (top2[:, 0] - top2[:, 1]).tolist()
    at = logits[f]
    rank = lambda t: int((at > at[t]).sum())
    prefix = margins[:f]
    return dict(
        first_divergence=f, token_a=ta[f], token_b=tb[f], fp32_rank_a=rank(ta[f]), fp32_rank_b=rank(tb[f]),
        fp32_top5=torch.topk(at, 5).indices.tolist(), fp32_top2_margin=margins[f],
        fp32_gap_a_b=float(abs(at[ta[f]] - at[tb[f]])),
        prefix_margin_median=statistics.median(prefix) if prefix else None,
        margin_percentile_in_prefix=(sum(m <= margins[f] for m in prefix) / len(prefix)) if prefix else None,
    )


def summarize(rows: list[dict]) -> dict:
    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
    m = [r["fp32_top2_margin"] for r in rows]
    pct = [r["margin_percentile_in_prefix"] for r in rows if r["margin_percentile_in_prefix"] is not None]
    return dict(
        divergences=len(rows),
        both_in_fp32_top2=sum(1 for r in rows if r["fp32_rank_a"] <= 1 and r["fp32_rank_b"] <= 1),
        median_first_divergence=statistics.median([r["first_divergence"] for r in rows]) if rows else None,
        margin_median=q(m, 0.5), margin_p90=q(m, 0.9), margin_max=max(m) if m else None,
        percentile_median=q(pct, 0.5), percentile_p90=q(pct, 0.9),
        prompt_length_mismatches=sum(1 for r in rows if not r["prompt_length_matches"]),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory holding side A's arm subdirectories")
    ap.add_argument("--runs-b", default=None, help="directory for side B (default: --runs)")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--rep", type=int, default=0, help="repetition for side A")
    ap.add_argument("--rep-b", type=int, default=None, help="repetition for side B (default: --rep)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default=str(REPO / "data" / "prompts" / "eval64.jsonl"))
    ap.add_argument("--system", default=MPK_SYSTEM, help="system prompt; pass '' for none (Hazy)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prompts = {json.loads(l)["prompt_id"]: json.loads(l)["prompt"]
               for l in Path(args.prompts).read_text().splitlines() if l.strip()}
    A = pick(load_runs(args.runs), args.a, args.rep)
    B = pick(load_runs(args.runs_b or args.runs), args.b, args.rep if args.rep_b is None else args.rep_b)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    common = sorted(set(A) & set(B))
    rows = []
    for pid in common:
        ta, tb = A[pid]["token_ids"], B[pid]["token_ids"]
        f = first_divergence(ta, tb)
        if f < 0 or f >= min(len(ta), len(tb)):
            continue
        pids = prompt_ids(tok, prompts[pid], args.system or None)
        rec_len = A[pid].get("prompt_length")
        with torch.no_grad():
            ids = torch.tensor([pids + ta[:f]], device=device)
            logits = model(ids).logits[0, len(pids) - 1:].float().cpu()
        row = dict(prompt_id=pid, prompt_length_matches=(rec_len is None or rec_len == len(pids)))
        row.update(divergence_row(logits, f, ta, tb))
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = dict(runs_a=args.runs, runs_b=args.runs_b or args.runs, a=args.a, b=args.b, rep_a=args.rep,
               rep_b=args.rep if args.rep_b is None else args.rep_b, model=args.model, device=device,
               pairs=len(common), **summarize(rows), rows=rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{len(common)} pairs, {len(rows)} divergences, {out['both_in_fp32_top2']} with both branch tokens "
          f"in the fp32 top 2, median margin {out['margin_median']}, median prefix percentile "
          f"{out['percentile_median']}")


if __name__ == "__main__":
    main()
