# Cohere megakernel: read-only determinism audit

Source: cohere-ai/cohere-megakernel @ 67d0b9c (2026-09-08), read on 2026-12-04, nothing built or run. Model: North Mini Code 1.0 (30B MoE, 128 experts, D = 2048, one dense prefix FFN, parallel attention + FFN per layer, SWA 4096 with full attention every 4th layer). H100 / sm_90a / BF16, compiled per batch size 1, 2, 4 or 8. Line numbers are `src/decode/megakernel.cuh` unless stated.

## Result (2026-12-05)

Confirmed on a Modal H100 with the real checkpoint (docs/run_log.md, 2026-12-05): stock decode gives a different logit stream on every relaunch from the first step, prefill is identical, and setting split-K 1 for O-proj and the router makes decode bitwise deterministic over 32 prompts x 5 runs x 256 tokens, at 12.5% cost.

## Prediction

At batch size 1 the decode step is **not run-to-run deterministic**: two split-K GEMMs add four bf16 partials in arrival order, and one of them produces the router logits, so a near-tie can switch experts, not just a token. Hazy's other problem (missing release/acquire) is fixed here.

## Every cross-CTA reduction

| Op | split-K (default tiling, all BS) | Combine | Order-dependent? |
|---|---|---|---|
| O-proj → `x_attn` | 4 | TMA bf16 `store_add_async` into a zeroed buffer (2213) | **Yes**: four addends rounded in arrival order |
| Router → `router_logits` | 4 | TMA bf16 `store_add_async` into a zeroed row (2282) | **Yes**, and it feeds top-k expert selection |
| Dense down → `x_ffn` (prefix layer only) | 2 | bf16 add into a zeroed buffer | No: 0 + a is exact, a + b = b + a |
| LM head → `lm_logits` | 1 | plain store | No |
| MoE down → `moe_down_out` | 1 (enforced, schedule.py:1019) | plain store | No |
| MoE combine (default arm) | | fp32 accumulate over top-k in k order, one bf16 round (`moe_combine_op`) | No |
| MoE combine, `--moe-combine-atomic-tma` arm (off by default) | | bf16 `cp.reduce.async.bulk` per expert (2351: "Nondeterministic order across topk/split contributors") | Yes, opt-in only |
| Residual + RMSNorm | | fp32 `resid + x_attn + x_ffn`, fixed order (2873–2920) | No |
| Attention split-KV combine | up to 16 splits at ≤ 64k tokens | `attn_combine`, one CTA per (row, kv head) | Not checked in detail; split count is fixed for a given batch and length |

## Ties and selection

1. Router top-k: ties go to the lower expert id in both the per-lane scan and the warp reduction (2490–2515). Deterministic given the logits.
2. Greedy sampling (`nmc_greedy_partial_kernel` / `nmc_greedy_final_kernel`, runtime.cu:642–818): ties go to the lower token id at every level. The tie bug we filed for mirage (#858) is not present.

## Memory ordering

`arrive_cross_sm` issues `fence.proxy.async` + `__threadfence()` before the counter `atomicAdd` (release, including async-proxy TMA stores); `wait_cross_sm` spins on a volatile load and then issues `__threadfence()` (acquire) (561–640). Hazy has these fences commented out; here they are in the shared helper, so every producer/consumer edge gets them. The commented-out copy in `inst_arrive_out` (2122) is redundant with the helper, not missing.

## Batch effects (BS > 1)

1. **Expert slot order**: a token's row within an expert's GEMM tile comes from `atomicAdd(&expert_counts[...])` (2536), so it changes run to run when several rows pick the same expert. It matters only if the MoE GEMM is not row-invariant. The capacity `rows_per_expert` is at least BS, so no token is dropped.
2. **Attention split count** depends on `batch × kv_heads` and the sequence length (schedule.py `_choose_attn_splits`, `_attn_drain_splits_by_row`), so a request's attention tiling changes with batch occupancy: expect batch variance, as on MPK.
3. Tiling is compiled per BS (`default_nmc_tiling_for_bs`); the split-K values above are the same at every BS.

## A mitigation arm without kernel edits

`split_k` is a per-op field of the tiling table (schedule.py:603–620). Setting O-proj and router to `split_k=1` removes both order-dependent combines (the schedule only requires KV heads to divide O-proj split-K). If the prediction is right, BS = 1 becomes bitwise deterministic at the cost of less parallelism in two small GEMMs. Per-op split-K = 1 is the analogue of Hazy's fixed-order combine, with fences already in place.

## Verify vs decode

The megakernel is decode-only. The engine's only multi-token path is the torch/Triton prefill (`src/prefill/torch_prefill.py`), which computes the final hidden state for every position (`_nmc_prefill_forward_from_ids`) and samples from the last one. Speculative decoding in this engine would verify drafts on that path, so the parity question is prefill-path logits vs megakernel decode tokens: the case of verifying on a different kernel than decoding, in its strongest form.

Result (2026-12-05): verifying on the megakernel itself instead, k drafts as k+1 batch rows sharing the sequence's KV pages, is possible without kernel edits, because attention waits on a per-layer, per-KV-head QKV barrier that counts every row. With a batch- and length-independent tiling it is bitwise identical to plain decoding (findings section 7).
