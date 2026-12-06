"""Speculative decoding verified inside the Cohere megakernel, against plain decoding.

The engine's only multi-token path is the torch/Triton prefill, and verifying drafts on
it disagrees with the megakernel's own decode on near-ties (findings section 7). This
driver verifies on the megakernel instead, with no kernel change:

  * one batch-1 prefill; its KV blocks are rebound into a batch-(k+1) handle;
  * each step, rows 1..k get row 0's page table, row i runs at position L+i with input
    token draft[i-1] (row 0: the last accepted token), so one launch computes the k+1
    next-token logits of the sequence. Attention for every row waits on the per-layer,
    per-KV-head QKV barrier, which counts all rows' QKV tiles, so row i reads the K/V
    that rows < i wrote in the same layer;
  * greedy acceptance: drafts are kept while they equal the row's argmax, then the
    first differing row's argmax is emitted.

With a tiling that does not depend on batch size or context length (cohere_repeat.py
--variant fixed), row i computes the same bits as plain decode at batch 1 at that
position, so speculative decoding must be token- and logit-identical to plain decoding.
k = 0 runs plain decoding through the same loop. Drafts come from prompt lookup over
prompt + output (the longest of the last --ngram..1 tokens that occurred before).

Per prompt and k: the tokens, a hash of the logits row behind every emitted token, the
number of launches, accepted drafts and wall time. --check-upstream also runs upstream's
run_mk_decode_from_prefill at batch 1 and compares it with k = 0.

--temps runs every comparison at each temperature with seeded Gumbel-max sampling: the
token at output index j is argmax(logits / T + g_j), where g_j is Gumbel noise drawn from
(--seed, prompt index, j) alone. Plain and speculative decoding therefore share the
noise at every output index, so accepting a draft when it equals its row's perturbed
argmax samples the same sequence as plain decoding (no rejection step is needed), and
any divergence comes from the logits. T = 0 is greedy. --plain-reps 2 adds a second
plain run per temperature (run-to-run comparison, key "0r1").
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from cohere_repeat import first_diff, set_variant, sha


def propose(ctx: list[int], k: int, ngram: int) -> list[int]:
    for n in range(min(ngram, len(ctx) - 1), 0, -1):
        pat = ctx[-n:]
        for j in range(len(ctx) - n - 1, -1, -1):
            if ctx[j : j + n] == pat:
                return ctx[j + n : j + n + k]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--ntok", type=int, default=64)
    ap.add_argument(
        "--ks", default="0,1,3,7", help="draft lengths; batch k+1 in 1,2,4,8"
    )
    ap.add_argument("--variants", default="fixed")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--check-upstream", action="store_true")
    ap.add_argument("--temps", default="0", help="sampling temperatures; 0 is greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plain-reps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    if 0 not in ks or any(k + 1 not in (1, 2, 4, 8) for k in ks):
        raise SystemExit("--ks must include 0 and use k + 1 in 1, 2, 4, 8")
    temps = [float(t) for t in args.temps.split(",")]
    if any(t < 0 for t in temps):
        raise SystemExit("--temps must be non-negative")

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
    eos = getattr(cfg, "eos_token_id", None)
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    weights = P.load_weights(
        checkpoint=str(args.checkpoint),
        cfg=cfg,
        device=device,
        dtype=dtype,
        upgate_chunk=64,
        moe_upgate_chunk=64,
    )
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
        # room for the k draft positions written past the last emitted token
        "max_new_tokens": args.ntok + 8,
        "temperature": 0.0,
        "top_p": 1.0,
    }

    def pick(logits: torch.Tensor, start: int, T: float, pidx: int) -> list[int]:
        """Token for each logits row; row i is output index start + i."""
        lg = logits.float()
        if T == 0.0:
            return torch.argmax(lg, dim=-1).tolist()
        out = []
        for i in range(lg.shape[0]):
            g = torch.Generator(device=device)
            g.manual_seed((args.seed * 1_000_003 + pidx) * 1_000_003 + start + i)
            u = torch.rand(lg.shape[1], generator=g, device=device)
            u = u.clamp_(min=torch.finfo(torch.float32).tiny, max=1.0 - 2**-24)
            out.append(int(torch.argmax(lg[i] / T - torch.log(-torch.log(u)))))
        return out

    def generate(prompt: str, k: int, T: float = 0.0, pidx: int = 0) -> dict:
        K = k + 1
        pre = P.run_reference_prefill(prompt=prompt, batch=1, **prefill_kw)
        kv = pre.kv_cache
        registry = None
        try:
            prompt_ids = pre.input_ids[0, : pre.prompt_len].tolist()
            L = int(pre.prompt_len)
            i32 = {"device": device, "dtype": torch.int32}
            if K > 1:
                pt = torch.full((kv.num_layers, K, kv.max_pages), -1, **i32)
                csl = torch.zeros((K,), **i32)
                ra = torch.zeros((K,), **i32)
                handle = kv.rebind([0] + [-1] * k, pt, csl, ra)
                kv.close()
                kv = dataclasses.replace(
                    kv,
                    page_table=pt,
                    cache_seqlens=csl,
                    row_active=ra,
                    handle=handle,
                    batch_size=K,
                )
            shim = SimpleNamespace(
                input_ids=pre.input_ids[:1].expand(K, -1).contiguous(),
                hidden=pre.hidden,
                next_token=pre.next_token.reshape(-1)[:1].expand(K).contiguous(),
                cos=pre.cos,
                sin=pre.sin,
                prompt_len=L,
                kv_cache=kv,
            )
            tiling = S.default_nmc_tiling_for_bs(batch=K, moe_combine_atomic_tma=False)
            registry = S.build_nmc_rr_decode_variant_registry(
                cfg=cfg,
                batch=K,
                num_sms=num_sms,
                device=device,
                tiling=tiling,
                num_layers=int(cfg.num_hidden_layers),
                launch_mode="all",
                page_block=int(kv.page_block),
                max_attn_splits=S.DEFAULT_MAX_ATTN_SPLITS,
                min_attn_chunk=S.DEFAULT_MIN_ATTN_CHUNK,
                min_context_len=L + 1,
                max_context_len=L + args.ntok + K,
                attn_drain=True,
                attn_drain_sms=None,
                moe_drain_sms=None,
                rr_dependency_affinity=False,
                ablation=False,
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
            registry.ensure_jit_handles(library=library)

            gen = [int(pre.next_token.reshape(-1)[0])]
            hashes: list[str] = []
            accepted: list[int] = []
            drafted: list[int] = []
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            while len(gen) < args.ntok and not (
                eos is not None and gen[-1] == int(eos)
            ):
                d = propose(prompt_ids + gen, k, args.ngram) if k else []
                d = d[: args.ntok - len(gen) - 1]
                n = len(d)
                positions = [L + i for i in range(K)]
                if K > 1:
                    off = [1] + [0] * k
                    kv.step_decode_positions([L] + [0] * k, off)
                    if n:
                        kv.step_decode_positions([L + n] + [0] * k, off)
                    pt[:, 1:, :] = pt[:, :1, :]
                    csl.copy_(torch.tensor(positions, **i32))
                    ra.copy_(torch.tensor([1] * (n + 1) + [0] * (k - n), **i32))
                else:
                    kv.step_decode_positions([L], [1])
                variant, _ = S._activate_nmc_decode_variant(
                    state, context_len=L + n + 1
                )
                S._refresh_attn_drain_queue(state, cache_seqlens=positions)
                S._reset(state)
                S._seed(
                    state,
                    weights,
                    cfg,
                    torch.tensor([gen[-1]] + d + [gen[-1]] * (k - n), device=device),
                )
                S._launch_nmc_decode(
                    handle=registry.jit_handle_for(variant), state=state, device=device
                )
                logits = state.tensors["lm_logits"]
                out = pick(logits[: n + 1], len(gen), T, pidx)
                m = 0
                while m < n and d[m] == out[m]:
                    m += 1
                for i in range(m + 1):
                    hashes.append(sha(logits[i]))
                    gen.append(int(out[i]))
                    if eos is not None and out[i] == int(eos):
                        break
                drafted.append(n)
                accepted.append(m)
                L += m + 1
            torch.cuda.synchronize(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if registry is not None:
                registry.close()
            kv.close()
            pre.close()
        gen = gen[: args.ntok]
        return {
            "tokens": gen,
            "logit_hashes": hashes[: len(gen) - 1],
            "launches": len(accepted),
            "drafted": sum(drafted),
            "accepted": sum(accepted),
            "wall_ms": wall_ms,
            "ms_per_token": wall_ms / max(len(gen) - 1, 1),
        }

    def upstream(prompt: str) -> dict:
        step_hashes: list[str] = []
        stock_sample = S._sample

        def hashing_sample(logits, temperature, gumbel):
            step_hashes.append(sha(logits[0].to(torch.bfloat16)))
            return stock_sample(logits, temperature, gumbel)

        S._sample = hashing_sample
        pre = P.run_reference_prefill(prompt=prompt, batch=1, **prefill_kw)
        try:
            out = S.run_mk_decode_from_prefill(
                prefill=pre,
                weights=weights,
                cfg=cfg,
                num_sms=num_sms,
                max_new_tokens=args.ntok,
                temperature=0.0,
                gumbel_sampler=False,
                max_attn_splits=S.DEFAULT_MAX_ATTN_SPLITS,
                min_attn_chunk=S.DEFAULT_MIN_ATTN_CHUNK,
                fast=False,
                decode_timeout_sec=0.0,
                cpp_runtime=False,
                attn_drain=True,
                attn_drain_sms=None,
                moe_drain_sms=None,
                profile_path=None,
                profile_max_events=65536,
                rr_dependency_affinity=False,
                moe_combine_atomic_tma=False,
                ablation=False,
            )
        finally:
            pre.close()
            S._sample = stock_sample
        return {
            "tokens": [int(t) for t in out["token_ids"]],
            "logit_hashes": step_hashes,
        }

    prompts = [
        json.loads(line)
        for line in args.prompts.read_text().splitlines()
        if line.strip()
    ][: args.limit]
    results = []

    def dump() -> None:
        meta = {
            "ks": ks,
            "variants": args.variants.split(","),
            "ntok": args.ntok,
            "ngram": args.ngram,
            "temps": temps,
            "seed": args.seed,
            "plain_reps": args.plain_reps,
            "num_sms": num_sms,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"meta": meta, "results": results}))

    for variant in args.variants.split(","):
        set_variant(S, variant)
        for (pidx, p), T in ((x, T) for x in enumerate(prompts) for T in temps):
            rec = {"variant": variant, "prompt_id": p["prompt_id"], "runs": {}}
            if args.temps != "0":
                rec["temperature"] = T
            for k in ks:
                rec["runs"][str(k)] = generate(p["prompt"], k, T, pidx)
            if args.plain_reps == 2:
                rec["runs"]["0r1"] = generate(p["prompt"], 0, T, pidx)
            base = rec["runs"]["0"]
            rec["vs_plain"] = {
                str(k): {
                    "tokens_equal": r["tokens"] == base["tokens"],
                    "first_diff": first_diff(r["tokens"], base["tokens"]),
                    "hashes_equal": r["logit_hashes"] == base["logit_hashes"],
                }
                for k, r in rec["runs"].items()
                if k != "0"
            }
            if args.check_upstream and T == 0.0:
                u = upstream(p["prompt"])
                rec["upstream_vs_plain"] = {
                    "tokens_equal": u["tokens"] == base["tokens"],
                    "first_diff": first_diff(u["tokens"], base["tokens"]),
                    "hashes_equal": u["logit_hashes"] == base["logit_hashes"],
                }
            results.append(rec)
            dump()
            summary = {
                k: (
                    v["tokens_equal"],
                    v["hashes_equal"],
                    rec["runs"][k]["accepted"],
                    round(rec["runs"][k]["ms_per_token"], 2),
                )
                for k, v in rec["vs_plain"].items()
            }
            print(
                f"[spec] {variant} {p['prompt_id']} T={T} plain "
                f"{base['ms_per_token']:.2f} ms/tok {summary} "
                f"upstream={rec.get('upstream_vs_plain')}",
                flush=True,
            )

    dump()
    print(f"[spec] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
