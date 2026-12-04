"""Per-token agreement of a run's greedy tokens with fp32 on the run's own prefix (E5).

Each run's tokens are fed through a Hugging Face fp32 eager model in one teacher-forced
pass. At every generated position the script checks whether the run's token is the fp32
argmax given exactly the run's prefix. Unlike a first-divergence comparison, one flip
does not change the later positions' prefixes, so the disagreement rate measures the
accumulation precision of the megakernel per token, and the position of the first
disagreement gives the length dimension of H4.

  python experiments/margins/fp32_agreement.py --runs results/hazy/<gpu>/e3_l32_r20_n256 \\
      --arm mk --rep 0 --model meta-llama/Llama-3.2-1B-Instruct --system "" \\
      --out results/margins/fp32agree__hazy_base.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from margin_at_divergence import MPK_SYSTEM, pick, prompt_ids  # noqa: E402
from mkparity.analysis import load_runs  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--ntok", type=int, default=256, help="generated positions to score"
    )
    ap.add_argument(
        "--prompts", default=str(REPO / "data" / "prompts" / "eval64.jsonl")
    )
    ap.add_argument(
        "--system", default=MPK_SYSTEM, help="system prompt; pass '' for none (Hazy)"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; results are never overwritten")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = {
        json.loads(line)["prompt_id"]: json.loads(line)["prompt"]
        for line in Path(args.prompts).read_text().splitlines()
        if line.strip()
    }
    runs = pick(load_runs(args.runs), args.arm, args.rep)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    rows = []
    for pid in sorted(runs):
        toks = runs[pid]["token_ids"][: args.ntok]
        pids = prompt_ids(tok, prompts[pid], args.system or None)
        with torch.no_grad():
            logits = (
                model(torch.tensor([pids + toks]))
                .logits[0, len(pids) - 1 : len(pids) - 1 + len(toks)]
                .float()
            )
        top2 = logits.topk(2, dim=-1)
        argmax = top2.indices[:, 0].tolist()
        disagree = [i for i, (t, a) in enumerate(zip(toks, argmax)) if t != a]
        margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        rows.append(
            {
                "prompt_id": pid,
                "n": len(toks),
                "prompt_length_matches": runs[pid].get("prompt_length")
                in (None, len(pids)),
                "disagreements": len(disagree),
                "first_disagreement": disagree[0] if disagree else None,
                "disagreement_margins": [round(margins[i], 4) for i in disagree],
            }
        )
        print(
            json.dumps(
                {k: v for k, v in rows[-1].items() if k != "disagreement_margins"}
            ),
            flush=True,
        )
    n_tok = sum(r["n"] for r in rows)
    n_dis = sum(r["disagreements"] for r in rows)
    firsts = [
        r["first_disagreement"] for r in rows if r["first_disagreement"] is not None
    ]
    summary = {
        "runs": args.runs,
        "arm": args.arm,
        "rep": args.rep,
        "model": args.model,
        "prompts": len(rows),
        "tokens": n_tok,
        "disagreements": n_dis,
        "disagreement_rate": n_dis / n_tok if n_tok else None,
        "prompts_without_disagreement": sum(
            r["first_disagreement"] is None for r in rows
        ),
        "median_first_disagreement": statistics.median(firsts) if firsts else None,
        "prompt_length_mismatches": sum(not r["prompt_length_matches"] for r in rows),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(summary, rows=rows), indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
