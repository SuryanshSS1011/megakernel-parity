"""Locate where Hazy's run-to-run differences enter, on one prompt.

1. Reports whether the loaded mk_llama was built with FIXED_ORDER_COMBINE and whether
   the interpreter passes the fp32 partials buffer.
2. Relaunches the very same decode step (same token, same position, same KV cache)
   --relaunch times and hashes the logits, hidden_states and every layer's K/V row the
   step writes. Differences here arise within one forward pass, so they cannot come
   from state left over by an earlier repeat. The first layer whose K/V row differs
   bounds where the nondeterminism enters (layer l's K/V depend on layers < l only).

  python hazy_diag.py --hazy-root /opt/Megakernels --prompts eval64.jsonl --relaunch 10 --out d.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hazy_repeat import build


def h(t) -> str:
    import torch

    t = t.detach().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:12]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--hazy-root", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--prompt-index", type=int, default=0)
    ap.add_argument("--relaunch", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from megakernels.generators import MK_Generator
    from megakernels.model_types import BatchState
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    tok, model, interp, builder = build(Path(args.hazy_root), args.model)
    mod = sys.modules.get("mk_llama")
    report = {
        "mk_llama_fixed_order_combine": bool(
            getattr(mod, "FIXED_ORDER_COMBINE", False)
        ),
        "interp_fixed_order_combine": bool(
            getattr(interp, "fixed_order_combine", False)
        ),
    }

    lines = Path(args.prompts).read_text().splitlines()
    pr = [json.loads(x) for x in lines if x.strip()][args.prompt_index]
    text = tok.apply_chat_template(
        [{"role": "user", "content": pr["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
        model.device
    )
    plen = ids.shape[-1]
    pre = model(
        BatchState(input_ids=ids, position_ids=torch.arange(plen, device=model.device))
    )
    first = pre.output_ids[:, -1:]

    schedule = builder.build(model)
    tensorize_instructions(schedule.globs, assign_to_sms("rr", schedule=schedule))
    g = schedule.globs
    gen = MK_Generator(model, interp, schedule)
    rows = []
    for i in range(args.relaunch):
        gen.run(first, plen)
        torch.cuda.synchronize()
        kv = [
            h(g.k_cache[layer, 0, plen]) + "/" + h(g.v_cache[layer, 0, plen])
            for layer in range(g.k_cache.shape[0])
        ]
        row = {
            "logits": h(g.logits),
            "hidden": h(g.hidden_states),
            "kv_layers": kv,
            "argmax": int(g.logits.float().argmax()),
        }
        if getattr(g, "down_proj_partials", None) is not None:
            row["partials_abs_sum"] = float(g.down_proj_partials.abs().sum())
        rows.append(row)
        print(
            i,
            row["logits"],
            row["hidden"],
            row["argmax"],
            row.get("partials_abs_sum"),
            flush=True,
        )
    n_layers = len(rows[0]["kv_layers"])
    first_kv_diff = next(
        (
            layer
            for layer in range(n_layers)
            if len({r["kv_layers"][layer] for r in rows}) > 1
        ),
        None,
    )
    report.update(
        prompt_id=pr["prompt_id"],
        plen=plen,
        relaunches=args.relaunch,
        distinct_logits=len({r["logits"] for r in rows}),
        distinct_hidden=len({r["hidden"] for r in rows}),
        first_layer_with_distinct_kv=first_kv_diff,
        n_layers=n_layers,
        rows=rows,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
