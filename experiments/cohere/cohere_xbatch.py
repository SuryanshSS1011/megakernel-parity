"""Does one batch row's output depend on what the other rows contain?

Quantamination (Foerster et al., arXiv:2604.26505) recovers a co-batched user's tokens
through per-tensor dynamic activation quantization, whose scale is shared by the whole
batch. The Cohere megakernel runs bf16 with no activation quantization, but any value
shared across rows (a schedule choice, a split count, an arrival order) is the same
kind of channel. This driver measures it directly: a probe prompt sits in row 0, the
other rows hold neighbour prompts, and the probe's logits are hashed at every decode
step (bf16 bits). If the hashes never change with the neighbours, nothing about them
reaches the probe's output.

Every row is prefilled at batch 1 into its own row of a batch-K KV handle (upstream's
continuous-batching nmc_prefill_into_slot), so the batched torch prefill, which is
itself batch-variant, is not involved. Decode then follows upstream's loop: one launch
per step, ragged positions, the context bucket picked by the longest row.

Per probe, batch size and variant, the neighbour sets are:
  same      the neighbour set A, run --reps times (the run-to-run floor);
  content   --sets sets with A's token lengths and different tokens;
  length    --sets sets of other lengths, some past the 1K and 2K context buckets;
plus the probe alone at batch 1 through the same loop.

stock decode is nondeterministic run to run (arrival-order split-K), so a content
effect would hide under its noise; split1 is deterministic and keeps the stock
attention-split policy (per-row splits balanced over the whole batch's KV length, and
the bucket set by the longest row); fixed makes the tiling independent of both.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from cohere_repeat import set_variant, sha

LONG = (1500, 3000)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--batches", default="2,8")
    ap.add_argument("--variants", default="split1,fixed")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--sets", type=int, default=4)
    ap.add_argument("--ntok", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    if any(b not in (2, 4, 8) for b in batches):
        raise SystemExit("--batches must be in 2, 4, 8")

    sys.path.insert(0, str(args.src / "src"))
    import decode.schedule as S
    import native
    import prefill.torch_prefill as P
    from transformers import AutoTokenizer

    native.bind(library_path=str(args.lib), debug=False)
    library = native.ext()
    device, dtype = torch.device("cuda"), torch.bfloat16
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    cfg = P.NmcConfig.from_checkpoint(str(args.checkpoint))
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    weights = P.load_weights(
        checkpoint=str(args.checkpoint),
        cfg=cfg,
        device=device,
        dtype=dtype,
        upgate_chunk=64,
        moe_upgate_chunk=64,
    )

    prompts = [
        json.loads(line)
        for line in args.prompts.read_text().splitlines()
        if line.strip()
    ]
    ids = {
        p["prompt_id"]: P.encode_prompt(
            tokenizer=tok,
            prompt=p["prompt"],
            device=device,
            raw_prompt=False,
            add_special_tokens=False,
        )[0].tolist()
        for p in prompts
    }
    pool = list(ids.values())
    max_context = max(max(map(len, pool)), *LONG) + args.ntok + 8
    cos, sin = P.build_rope(max_context, cfg, device)

    def fill(src: list[int], n: int) -> list[int]:
        return (src * (n // len(src) + 1))[:n]

    def neighbour_sets(probe: str, K: int) -> list[tuple[str, list[list[int]]]]:
        # same sets for every variant
        rng = random.Random(f"{args.seed}-{probe}-{K}")
        others = [v for k, v in ids.items() if k != probe]
        a = rng.sample(others, K - 1)
        sets = [("same", a)] * args.reps
        for _ in range(args.sets):
            src = rng.sample([o for o in others if o not in a], K - 1)
            sets.append(("content", [fill(s, len(x)) for s, x in zip(src, a)]))
        for j in range(args.sets):
            src = rng.sample(others, K - 1)
            lens = [len(s) for s in src]
            lens[0] = LONG[j % len(LONG)] if j >= args.sets // 2 else lens[0]
            sets.append(("length", [fill(s, n) for s, n in zip(src, lens)]))
        return sets

    def run(rows: list[list[int]], registry, tiling) -> dict:
        K = len(rows)
        kv = P.allocate_paged_kv(
            cfg=cfg,
            batch=K,
            max_seq=max_context,
            page_block=64,
            device=device,
            dtype=dtype,
            frac_vram_utilization=0.80,
            required_max_seq=max_context,
        )
        try:
            kv.row_active.zero_()
            kv.cache_seqlens.zero_()
            first, base, cached = [], [], []
            for r, row in enumerate(rows):
                t, n, c = P.nmc_prefill_into_slot(
                    session_kv=kv,
                    row=r,
                    input_ids=torch.tensor([row], device=device),
                    weights=weights,
                    cfg=cfg,
                    cos=cos,
                    sin=sin,
                    prefill_chunk_size=8192,
                    temperature=0.0,
                    top_p=1.0,
                )
                first.append(t)
                base.append(n)
                cached.append(c)
            shim = P.NmcReferencePrefillState(
                input_ids=torch.zeros((K, 1), device=device, dtype=torch.long),
                hidden=torch.zeros((K, 1, cfg.hidden_size), device=device, dtype=dtype),
                next_token=torch.zeros((K,), device=device, dtype=torch.long),
                cos=cos,
                sin=sin,
                kv_cache=kv,
                prompt_len=1,
                max_seq=max_context,
            )
            state = S.make_decode_state(
                library=library,
                prefill=shim,
                weights=weights,
                cfg=cfg,
                num_sms=num_sms,
                tiling=tiling,
                decode_registry=registry,
            )
            cur = torch.tensor(first, device=device)
            tokens, hashes, buckets = [first[0]], [], []
            for step in range(args.ntok - 1):
                pos = [b + step for b in base]
                variant, _ = S._activate_nmc_decode_variant(
                    state, context_len=max(pos) + 1
                )
                kv.step_decode_positions(pos, [1] * K)
                S._refresh_attn_drain_queue(state, cache_seqlens=pos)
                S._reset(state)
                S._seed(state, weights, cfg, cur)
                S._launch_nmc_decode(
                    handle=registry.jit_handle_for(variant), state=state, device=device
                )
                logits = state.tensors["lm_logits"]
                cur = torch.argmax(logits.float(), dim=-1)
                hashes.append(sha(logits[0]))
                tokens.append(int(cur[0]))
                buckets.append(int(variant.bucket_upper))
        finally:
            kv.close()
        return {
            "lengths": base,
            "cached_prefix": cached,
            "buckets": sorted(set(buckets)),
            "tokens": tokens,
            "hashes": hashes,
        }

    def registry_for(K: int):
        tiling = S.default_nmc_tiling_for_bs(batch=K, moe_combine_atomic_tma=False)
        reg = S.build_nmc_rr_decode_variant_registry(
            cfg=cfg,
            batch=K,
            num_sms=num_sms,
            device=device,
            tiling=tiling,
            num_layers=int(cfg.num_hidden_layers),
            launch_mode="all",
            page_block=64,
            max_attn_splits=S.DEFAULT_MAX_ATTN_SPLITS,
            min_attn_chunk=S.DEFAULT_MIN_ATTN_CHUNK,
            min_context_len=1,
            max_context_len=max_context,
            attn_drain=True,
            attn_drain_sms=None,
            moe_drain_sms=None,
            rr_dependency_affinity=False,
            ablation=False,
        )
        reg.ensure_jit_handles(library=library)
        return reg, tiling

    probes = [p["prompt_id"] for p in prompts[: args.probes]]
    results = []

    def dump() -> None:
        meta = {
            "probes": probes,
            "batches": batches,
            "variants": args.variants.split(","),
            "reps": args.reps,
            "sets": args.sets,
            "ntok": args.ntok,
            "seed": args.seed,
            "long_lengths": LONG,
            "max_context": max_context,
            "num_sms": num_sms,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"meta": meta, "results": results}))

    for variant in args.variants.split(","):
        set_variant(S, variant)
        regs = {K: registry_for(K) for K in [1, *batches]}
        try:
            alone = {p: run([ids[p]], *regs[1]) for p in probes}
            for K in batches:
                for probe in probes:
                    t0 = time.time()
                    trials = []
                    for kind, nb in neighbour_sets(probe, K):
                        r = run([ids[probe], *nb], *regs[K])
                        r["kind"] = kind
                        trials.append(r)
                    ref = trials[0]["hashes"]
                    agree = {
                        kind: [t["hashes"] == ref for t in trials if t["kind"] == kind]
                        for kind in ("same", "content", "length")
                    }
                    rec = {
                        "variant": variant,
                        "batch": K,
                        "probe": probe,
                        "alone": alone[probe],
                        "trials": trials,
                        "same_equal": agree["same"][1:],
                        "content_equal": agree["content"],
                        "length_equal": agree["length"],
                        "alone_equal": alone[probe]["hashes"] == ref,
                        "distinct_streams": len({tuple(t["hashes"]) for t in trials}),
                    }
                    results.append(rec)
                    dump()
                    print(
                        f"[xbatch] {variant} bs{K} {probe} same={rec['same_equal']} "
                        f"content={rec['content_equal']} length={rec['length_equal']} "
                        f"alone={rec['alone_equal']} distinct={rec['distinct_streams']} "
                        f"({time.time() - t0:.0f} s)",
                        flush=True,
                    )
        finally:
            for reg, _ in regs.values():
                reg.close()

    dump()
    print(f"[xbatch] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
