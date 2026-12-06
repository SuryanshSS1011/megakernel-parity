"""Real-weight determinism, batch position and prefill-path verify for the Cohere megakernel.

Drives upstream's own E2E path (torch_prefill.run_reference_prefill, then
schedule.run_mk_decode_from_prefill) with the North Mini Code checkpoint, greedy, on
real prompts. Complements batch_invariance.py, which runs single launches on synthetic
weights and a synthetic KV cache.

Per prompt:
  * --reps launches of prefill + megakernel decode at batch size 1. Records the tokens,
    a hash of every step's logits row (bf16 bits) and a hash of the prefill's last
    hidden state, so prefill and decode nondeterminism are told apart.
  * --bs 8: one extra launch with the prompt broadcast to 8 rows; every row is
    compared with the batch-1 run.
  * --verify: one prefill-path forward over prompt + the rep-0 completion. At each
    decode position the prefill path's argmax is compared with the megakernel's token
    (teacher-forced verify vs decode), and its fp32 top-2 margins are saved for every
    position, so any divergence above can be classified as a near-tie or not.

--variant split1 sets split-K to 1 for O-proj and the router, the two GEMMs whose four
bf16 partials are added in arrival order (docs/findings.md, section 7). --variant fixed also
makes the tiling independent of batch size and context length: MoE prefetch stages 0 at
every batch size (stock uses 1 above batch 1) and FIXED_ATTN_SPLITS attention splits for
every row, layer and length (stock picks them from batch x KV heads and the context
bucket). Batch rows then run the same arithmetic as batch 1.

Only upstream modules are imported; nothing upstream is modified. The decode loop's
module-level _sample is wrapped to hash each step's logits.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

FIXED_ATTN_SPLITS = 2


def set_variant(S, variant: str) -> None:
    """Patch decode.schedule for a variant; calling it again with another variant
    restores the stock functions first."""
    orig = S.__dict__.setdefault(
        "_mkparity_orig",
        {
            "tiling": S.default_nmc_tiling_for_bs,
            "choose": S._choose_attn_splits,
            "drain": S._attn_drain_splits_by_row,
        },
    )
    S.default_nmc_tiling_for_bs = orig["tiling"]
    S._choose_attn_splits = orig["choose"]
    S._attn_drain_splits_by_row = orig["drain"]
    if variant == "stock":
        return
    rep = dataclasses.replace

    def tiling(**kw):
        t = orig["tiling"](**kw)
        t = rep(
            t,
            oproj=rep(t.oproj, split_k=1),
            router=rep(t.router, split_k=1),
        )
        if variant == "fixed":
            t = rep(
                t,
                moe_upgate=rep(t.moe_upgate, prefetch_stages=0),
                moe_down=rep(t.moe_down, prefetch_stages=0),
            )
        return t

    S.default_nmc_tiling_for_bs = tiling
    if variant == "fixed":
        S._choose_attn_splits = lambda **kw: FIXED_ATTN_SPLITS
        S._attn_drain_splits_by_row = lambda *, batch, min_splits, **kw: [
            max(min_splits, FIXED_ATTN_SPLITS)
        ] * batch


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()[:16]


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src", type=Path, required=True, help="cohere-megakernel checkout"
    )
    ap.add_argument("--lib", type=Path, required=True, help="build/libmk_release.so")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True, help="eval64.jsonl")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--ntok", type=int, default=64, help="new tokens, prefill bootstrap included"
    )
    ap.add_argument("--bs", type=int, choices=(1, 8), default=1)
    ap.add_argument("--variant", choices=("stock", "split1", "fixed"), default="stock")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--num-sms", type=int, default=0, help="0: the device's SM count")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.src / "src"))
    import decode.schedule as S
    import native
    import prefill.torch_prefill as P
    from transformers import AutoTokenizer

    native.bind(library_path=str(args.lib), debug=False)
    device, dtype = torch.device("cuda"), torch.bfloat16
    num_sms = args.num_sms or torch.cuda.get_device_properties(0).multi_processor_count

    set_variant(S, args.variant)

    step_hashes: list[list[str]] = []
    stock_sample = S._sample

    def hashing_sample(logits, temperature, gumbel):
        step_hashes.append([sha(row.to(torch.bfloat16)) for row in logits])
        return stock_sample(logits, temperature, gumbel)

    S._sample = hashing_sample

    cfg = P.NmcConfig.from_checkpoint(str(args.checkpoint))
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    t0 = time.time()
    weights = P.load_weights(
        checkpoint=str(args.checkpoint),
        cfg=cfg,
        device=device,
        dtype=dtype,
        upgate_chunk=64,
        moe_upgate_chunk=64,
    )
    load_s = time.time() - t0
    emb = weights["model.embed_tokens.weight"]

    prefill_kw = {
        "weights": weights,
        "tokenizer": tok,
        "cfg": cfg,
        "device": device,
        "dtype": dtype,
        "raw_prompt": False,
        "page_block": 64,
        "prefill_chunk_size": 8192,
        "frac_vram_utilization": 0.80,
        "max_new_tokens": args.ntok,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    decode_kw = {
        "weights": weights,
        "cfg": cfg,
        "num_sms": num_sms,
        "max_new_tokens": args.ntok,
        "temperature": 0.0,
        "gumbel_sampler": False,
        "max_attn_splits": S.DEFAULT_MAX_ATTN_SPLITS,
        "min_attn_chunk": S.DEFAULT_MIN_ATTN_CHUNK,
        "fast": False,
        "decode_timeout_sec": 0.0,
        "cpp_runtime": False,
        "attn_drain": True,
        "attn_drain_sms": None,
        "moe_drain_sms": None,
        "profile_path": None,
        "profile_max_events": 65536,
        "rr_dependency_affinity": False,
        "moe_combine_atomic_tma": False,
        "ablation": False,
    }

    def launch(prompt: str, bs: int) -> dict:
        step_hashes.clear()
        pre = P.run_reference_prefill(prompt=prompt, batch=bs, **prefill_kw)
        try:
            pre_hash = sha(pre.hidden[:, -1])
            prompt_ids = pre.input_ids[0, : pre.prompt_len].tolist()
            out = S.run_mk_decode_from_prefill(prefill=pre, **decode_kw)
        finally:
            pre.close()
        rows = [list(map(int, r)) for r in out["token_ids_by_batch"]]
        return {
            "prompt_ids": prompt_ids,
            "prefill_hash": pre_hash,
            "rows": rows,
            "step_hashes": [list(h) for h in step_hashes],
            "tpot_ms": out["decode_wall_ms"] / max(len(out["decode_step_ms"]), 1),
        }

    def verify(prompt_ids: list[int], gen: list[int]) -> dict:
        ids = torch.tensor([prompt_ids + gen[:-1]], device=device)
        n = ids.shape[1]
        st = P._nmc_prefill_forward_from_ids(
            input_ids=ids,
            weights=weights,
            cfg=cfg,
            device=device,
            dtype=dtype,
            page_block=64,
            prefill_chunk_size=max(8192, n),
            frac_vram_utilization=0.80,
            max_seq=n + 1,
            temperature=0.0,
            top_p=1.0,
            trace=None,
        )
        try:
            hid = st.hidden[0, len(prompt_ids) - 1 :]  # positions predicting gen[0..]
            preds, margins = [], []
            for c in range(0, hid.shape[0], 64):
                h = hid[c : c + 64].float()
                # fp32 logits, the vocabulary in 16k slices so no full fp32 copy of
                # the embedding is held next to the KV arena.
                lg = torch.cat(
                    [
                        h @ emb[v : v + 16384].float().T
                        for v in range(0, emb.shape[0], 16384)
                    ],
                    dim=-1,
                )
                lg *= cfg.logit_scale
                top = lg.topk(2, dim=-1)
                preds += top.indices[:, 0].tolist()
                margins += (top.values[:, 0] - top.values[:, 1]).tolist()
        finally:
            st.close()
        # gen[0] is the prefill's own bootstrap token; decode produced gen[1:].
        agree = [int(p == g) for p, g in zip(preds[1:], gen[1:])]
        mism = [i + 1 for i, a in enumerate(agree) if not a]
        return {
            "n": len(agree),
            "agree": sum(agree),
            "mismatch_steps": mism,
            "mismatch_margins": [margins[i] for i in mism],
            "margins": margins,
        }

    prompts = [
        json.loads(line)
        for line in args.prompts.read_text().splitlines()
        if line.strip()
    ]
    results = []
    for p in prompts[: args.limit]:
        rec = {"prompt_id": p["prompt_id"], "reps": []}
        for r in range(args.reps):
            rec["reps"].append(launch(p["prompt"], 1))
            print(
                f"[cohere] {p['prompt_id']} rep {r} tpot {rec['reps'][-1]['tpot_ms']:.3f} ms",
                flush=True,
            )
        ref = rec["reps"][0]["rows"][0]
        rec["vs_r0"] = [
            {
                "tokens_equal": x["rows"][0] == ref,
                "first_diff": first_diff(x["rows"][0], ref),
                "hashes_equal": x["step_hashes"] == rec["reps"][0]["step_hashes"],
                "prefill_equal": x["prefill_hash"] == rec["reps"][0]["prefill_hash"],
            }
            for x in rec["reps"][1:]
        ]
        if args.bs == 8:
            b = launch(p["prompt"], 8)
            rec["bs8"] = b
            rec["bs8_vs_bs1"] = [
                {
                    "row": i,
                    "tokens_equal": row == ref,
                    "first_diff": first_diff(row, ref),
                }
                for i, row in enumerate(b["rows"])
            ]
        if args.verify:
            rec["verify"] = verify(rec["reps"][0]["prompt_ids"], ref)
        results.append(rec)
        print(f"[cohere] {p['prompt_id']} vs_r0={rec['vs_r0']}", flush=True)

    meta = {
        "variant": args.variant,
        "bs": args.bs,
        "reps": args.reps,
        "ntok": args.ntok,
        "num_sms": num_sms,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "weights_load_s": load_s,
        "tiling_bs1": json.loads(
            S.default_nmc_tiling_for_bs(batch=1, moe_combine_atomic_tma=False).as_json()
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "results": results}))
    print(f"[cohere] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
