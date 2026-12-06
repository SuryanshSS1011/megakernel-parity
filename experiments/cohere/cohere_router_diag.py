"""Expert routing of the megakernel vs the prefill path, position by position.

For each prompt: one megakernel greedy decode at batch size 1, capturing every MoE
layer's top-k experts after each decode launch; then one teacher-forced prefill-path
forward over the same tokens with upstream's trace hook, capturing every MoE layer's
router logits and top-k experts. At each decode position the two expert sets are
compared layer by layer, and the next-token argmax of both paths is compared with its
fp32 top-2 margin. Where the sets differ, the prefill path's router-logit gap between
its k-th and (k+1)-th expert is recorded, so a routing difference can be classified as
a near-tie in the router or not.

Question: do the large-margin verify mismatches (cohere_repeat.py --verify) coincide
with a routing difference?
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

import torch


class RouterTrace:
    """NmcPrefillTrace sink that keeps only the router stages, on the CPU."""

    pat = re.compile(r"layer_(\d+)_router_(logits|experts)$")

    def __init__(self) -> None:
        self.data: dict[tuple[int, str], torch.Tensor] = {}

    def record(
        self, *, name: str, tensor: torch.Tensor, token_start: int, token_end: int
    ) -> None:
        m = self.pat.match(name)
        if m:
            # compute_moe_routing flattens to [batch * tokens, features]; batch is 1.
            t = tensor.detach().float().cpu()
            self.data[(int(m.group(1)), m.group(2))] = t.reshape(-1, t.shape[-1])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", default=["p01_mt_bench"])
    ap.add_argument("--ntok", type=int, default=256)
    ap.add_argument("--variants", nargs="+", default=["stock", "split1"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.src / "src"))
    import decode.schedule as S
    import native
    import prefill.torch_prefill as P
    from transformers import AutoTokenizer

    native.bind(library_path=str(args.lib), debug=False)
    device, dtype = torch.device("cuda"), torch.bfloat16
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    stock_tiling = S.default_nmc_tiling_for_bs

    def split1_tiling(**kw):
        t = stock_tiling(**kw)
        return dataclasses.replace(
            t,
            oproj=dataclasses.replace(t.oproj, split_k=1),
            router=dataclasses.replace(t.router, split_k=1),
        )

    caps: list[torch.Tensor] = []
    stock_launch = S._launch_nmc_decode

    def capturing_launch(*, handle, state, device):
        r = stock_launch(handle=handle, state=state, device=device)
        torch.cuda.synchronize(device)
        caps.append(state.tensors["topk_experts"][:, 0].detach().cpu().clone())
        return r

    S._launch_nmc_decode = capturing_launch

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
    emb = weights["model.embed_tokens.weight"]
    prompts = {
        p["prompt_id"]: p
        for p in (
            json.loads(x) for x in args.prompts.read_text().splitlines() if x.strip()
        )
    }

    def decode(prompt: str) -> tuple[list[int], list[int], list[torch.Tensor]]:
        caps.clear()
        pre = P.run_reference_prefill(
            prompt=prompt, batch=1, weights=weights, tokenizer=tok, cfg=cfg, device=device, dtype=dtype,
            raw_prompt=False, page_block=64, prefill_chunk_size=8192, frac_vram_utilization=0.80,
            max_new_tokens=args.ntok, temperature=0.0, top_p=1.0,
        )  # fmt: skip
        try:
            prompt_ids = pre.input_ids[0, : pre.prompt_len].tolist()
            out = S.run_mk_decode_from_prefill(
                prefill=pre, weights=weights, cfg=cfg, num_sms=num_sms, max_new_tokens=args.ntok,
                temperature=0.0, gumbel_sampler=False, max_attn_splits=S.DEFAULT_MAX_ATTN_SPLITS,
                min_attn_chunk=S.DEFAULT_MIN_ATTN_CHUNK, fast=False, decode_timeout_sec=0.0,
                cpp_runtime=False, attn_drain=True, attn_drain_sms=None, moe_drain_sms=None,
                profile_path=None, profile_max_events=65536, rr_dependency_affinity=False,
                moe_combine_atomic_tma=False, ablation=False,
            )  # fmt: skip
        finally:
            pre.close()
        gen = [int(t) for t in out["token_ids_by_batch"][0]]
        # one capture per decode launch; launch k consumed gen[k] and produced gen[k + 1]
        return prompt_ids, gen, list(caps[-(len(gen) - 1) :])

    def prefill_path(
        prompt_ids: list[int], gen: list[int]
    ) -> tuple[RouterTrace, list[int], list[float]]:
        ids = torch.tensor([prompt_ids + gen[:-1]], device=device)
        n = ids.shape[1]
        trace = RouterTrace()
        st = P._nmc_prefill_forward_from_ids(
            input_ids=ids, weights=weights, cfg=cfg, device=device, dtype=dtype, page_block=64,
            prefill_chunk_size=max(8192, n), frac_vram_utilization=0.80, max_seq=n + 1,
            temperature=0.0, top_p=1.0, trace=trace,
        )  # fmt: skip
        try:
            hid = st.hidden[0, len(prompt_ids) - 1 :]
            preds, margins = [], []
            for c in range(0, hid.shape[0], 64):
                h = hid[c : c + 64].float()
                lg = torch.cat(
                    [
                        h @ emb[v : v + 16384].float().T
                        for v in range(0, emb.shape[0], 16384)
                    ],
                    dim=-1,
                )
                top = (lg * cfg.logit_scale).topk(2, dim=-1)
                preds += top.indices[:, 0].tolist()
                margins += (top.values[:, 0] - top.values[:, 1]).tolist()
        finally:
            st.close()
        return trace, preds, margins

    results = []
    for variant in args.variants:
        S.default_nmc_tiling_for_bs = (
            split1_tiling if variant == "split1" else stock_tiling
        )
        for pid in args.ids:
            prompt_ids, gen, mk = decode(prompts[pid]["prompt"])
            trace, preds, margins = prefill_path(prompt_ids, gen)
            moe_layers = sorted(
                layer for layer, kind in trace.data if kind == "experts"
            )
            # topk_experts has a slot for every layer (the dense prefix layer's
            # stays unused), so it is indexed by the absolute layer number.
            assert moe_layers[-1] < mk[0].shape[0], (moe_layers, tuple(mk[0].shape))
            topk = mk[0].shape[1]
            p0 = len(prompt_ids)
            steps = []
            for i in range(1, len(gen)):
                pos = p0 - 1 + i  # input token gen[i - 1], predicts gen[i]
                diffs = []
                for layer in moe_layers:
                    mk_set = set(mk[i - 1][layer].tolist())
                    pf_exp = trace.data[(layer, "experts")][pos].long()
                    if mk_set != set(pf_exp.tolist()):
                        lg = trace.data[(layer, "logits")][pos]
                        srt = lg.sort(descending=True).values
                        diffs.append({
                            "layer": layer,
                            "n_swapped": len(mk_set - set(pf_exp.tolist())),
                            "router_gap_k": float(srt[topk - 1] - srt[topk]),
                        })  # fmt: skip
                steps.append({
                    "i": i, "mk_token": gen[i], "pf_token": preds[i], "margin": margins[i],
                    "token_mismatch": preds[i] != gen[i], "routing_diffs": diffs,
                })  # fmt: skip
            mism = [s for s in steps if s["token_mismatch"]]
            routed = [s for s in steps if s["routing_diffs"]]
            gaps = [d["router_gap_k"] for s in steps for d in s["routing_diffs"]]
            summary = {
                "variant": variant, "prompt_id": pid, "steps": len(steps), "moe_layers": len(moe_layers),
                "token_mismatches": [(s["i"], round(s["margin"], 3), len(s["routing_diffs"])) for s in mism],
                "steps_with_routing_diff": len(routed),
                "layer_steps_with_routing_diff": len(gaps),
                "router_gap_max": max(gaps) if gaps else None,
                "router_gap_median": sorted(gaps)[len(gaps) // 2] if gaps else None,
            }  # fmt: skip
            print(json.dumps(summary), flush=True)
            results.append({"summary": summary, "steps": steps})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"gpu": torch.cuda.get_device_name(0), "results": results})
    )
    print(f"[router] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
