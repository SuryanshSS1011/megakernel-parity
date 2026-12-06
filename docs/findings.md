# Findings

Last updated 2026-12-06. Every number here comes from the files mapped in [results/README.md](../results/README.md). The [run log](https://github.com/SuryanshSS1011/megakernel-parity/blob/lab-notebook/docs/run_log.md) on the lab-notebook branch gives the job, date and cost behind each one.

## 1. Bottom line

| Question | Answer | Evidence |
|---|---|---|
| Is the Hazy megakernel run-to-run deterministic, and does a fixed-order combine of its bf16 partial sums fix it at under 2%? | No, and the fix needs a second part and costs 9% | 20 launches give 20 distinct logit streams on every prompt. The fixed-order fp32 combine alone leaves 8 of 10 relaunches distinct; adding release/acquire fences to the cross-SM handoffs makes 32 of 32 prompts repeat bit for bit in tokens and logits, at 9% latency |
| Does MPK's speculative decoding produce the same tokens as its plain decoding, and if not, is the attention kernel the cause? | No, and mostly yes, once two MPK bugs are separated out | 0 to 3% exact match at every draft length k, on near-ties. The linear tasks give a row the same bits at 1 to 7 rows, so the dependence on the number of rows is in the verify attention. Accepted drafts add differences only through a norm_linear bug |
| Does running verify and decode through one attention path restore parity at under 15% cost? | Yes at k = 1; parity holds at every k but costs more beyond it | Row-invariant verify (verify attention run as decode, row by row) plus lowest-index argmax ties makes speculative decoding at k = 1, 3 and 5 token-identical to plain decoding on 64/64 prompts, for both models. Cost over unmodified speculative decoding: 5 to 7% at k = 1, 33 to 45% at k = 3 |
| Does accumulation precision matter as much as order? | Precision sets fidelity, order sets determinism | Per-token disagreement with an fp32 model: Hazy bf16 combine 1.26%, fp32 combine 0.71 to 0.78% whatever the order, MPK 0.81%. fp32 accumulation removes about 40% of the disagreement; order changes determinism, not fidelity |
| Can one request's output reveal what else is in its batch, the channel Quantamination exploits through quantization? | Its length, under the stock attention policy; never its content | In the Cohere megakernel, row 0's logits never change with the other rows' content (192/192 trials), but change in every trial where another row pushes the batch past the 1K-token context bucket (0/96 identical). The fixed tiling removes it: 384/384 identical, and identical to running alone |
| Does sampling temperature change how often nondeterminism changes the text? | No | Stock Cohere decode gives identical text in a rerun on 8 to 10 of 32 prompts at every temperature from 0 to 1. With the fixed tiling, reruns and speculative decoding match plain decoding in tokens and logit bits at every temperature (32/32 each) |

Three more findings matter as much:

1. **MPK has correctness bugs that look like numerical divergence.** Four in the Ampere path of the pinned build, fixed and reported upstream, and three more in the older build (section 6). They were found because their fp32 margins are large where rounding gives near-ties: before any parity claim, the margin has to separate faults from rounding.
2. **Determinism and fidelity are independent**, as the emulator predicted. MPK is bitwise run-to-run deterministic on the A40, A100 and H100 at the older build and on both Amperes at the pinned build after the fixes. Yet its outputs still differ across GPUs, between plain and speculative decoding, between batch rows and between attention tilings. With the bugs excluded, every one of those differences sits on a near-tie.
3. **The same mechanism recurs in a third, independently written megakernel.** Cohere's kernel has the fences Hazy lacks but keeps arrival-order bf16 split-K combines, including on the MoE router logits. Reading the code predicted the cause, and a one-line tiling change makes decode bitwise deterministic at 13%. With a tiling that is also batch-independent, verifying drafts inside the megakernel makes speculative decoding bitwise identical to plain decoding at k = 1, 3 and 7, with no kernel change (section 7).

![Margin at the first differing token, by comparison](figures/margins.png)

## 2. What ran, and how it is measured

| System | Build | GPUs | Models | Notes |
|---|---|---|---|---|
| MPK (Mirage) | 3b0132d, 2025-09-23, the last build before its offline runtime | A40, A100, H100 | Qwen3-0.6B, Qwen3-1.7B | The only build where prompt-lookup speculative decoding works. On the A40 it does not fit in shared memory, so speculative runs used the A100 and H100 |
| MPK (Mirage) | ed771bd, pinned | A40, A100, H100 | Qwen3-1.7B, Qwen3-8B (A100) | Plain decoding only: prompt lookup is not connected to the current runtime on any backend. Our Ampere fixes and two Hopper codegen patches applied. Qwen3-8B does not build on the A40 |
| Hazy low-latency Llama | 7309cec | H100 | Llama-3.2-1B-Instruct | |
| Cohere megakernel | 67d0b9c | H100 | North Mini Code 1.0 (30B MoE, 128 experts, top-8) | Decode only; prefill is a separate torch/Triton path. Batch sizes 1 and 8, 32 prompts, 256 tokens |
| Hugging Face Transformers | stock | A40, CPU | Llama-3.2-1B, Qwen3-1.7B | Baseline for verify vs decode, bf16 and fp32; fp32 reference model for the margins and the fp32 agreement measure |

Decoding is greedy, with 512 new tokens on a fixed set of 64 prompts (Spec-Bench and HumanEval) unless stated otherwise. Exact-match rates carry 95% Wilson intervals in the [run log](https://github.com/SuryanshSS1011/megakernel-parity/blob/lab-notebook/docs/run_log.md). Three measures recur:

1. **Exact match:** two runs agree when every generated token is equal; their first differing token is the divergence point.
2. **Margin classification:** at each divergence point, the gap between the top two logits of an fp32 reference model on the shared prefix. Divergences from rounding sit at about 0.1 to 0.3, around the 1st percentile of their prefix's margins; faults show margins of several logits at ordinary positions.
3. **fp32 agreement:** each run's tokens are scored against an fp32 model on that run's own prefix, so one flip does not change every later position.

Every latency cost quoted below is recomputed from the committed records, with prompt-level bootstrap intervals, in [results/overheads.md](../results/overheads.md) (scripts/overheads.py).

## 3. Run-to-run determinism

| System | GPU | Repeats identical to the first run | Divergence margins |
|---|---|---|---|
| Hazy | H100 | 3 to 10 of 32 prompts per repeat; 20 of 20 distinct logit-hash streams on every prompt | near-ties (median 0.055 to 0.068) |
| Hazy, fixed-order combine + fences | H100 | 32/32 in tokens and every step's logit hash, in every repeat | none |
| MPK, older build | A40, A100, H100 | 8/8 in every repeat | none |
| MPK, pinned build, before the lm_head fix | A40 | 8/8 in all 4 repeats | none |
| MPK, pinned build, before the lm_head fix | A100 | 0 to 2 of 8 | 28 of 28 in the lm_head overwrite band |
| MPK, pinned build, after the lm_head fix | A40 and A100 (Qwen3-1.7B), A100 (Qwen3-8B) | 8/8 in all 4 repeats | none |
| MPK, pinned build | H100 | 1 to 2 of 8 | near-ties (median 0.10) |

![Determinism before and after each fix](figures/determinism.png)

**Hazy.** Relaunching the very same decode step (same token, position and KV cache) gives 10 distinct logit hashes out of 10, with K/V rows differing from layer 1. Reading the source found two causes:

1. the down-projection adds its four bf16 partial sums into the residual in whatever order they arrive, plus an ordering bug only in the stock kernel: a down-projection block waits only for its own up/gate range, then adds into hidden states that other ranges may still be reading;
2. no producer-to-consumer handoff through the global barrier counters has release/acquire ordering. The authors' fences are commented out at every TMA-store-then-signal, and no consumer has an acquire after its spin.

Each fix alone is not enough (single-step relaunch diagnostic):

| Variant (10 relaunches of one step) | Distinct logits | First layer with differing K/V |
|---|---|---|
| stock | 10 | 1 |
| fences only | 10 | 1 |
| fixed-order fp32 combine only | 8 | 2 |
| fixed-order combine + fences | 1 | none |
| fp32 combine in arrival order | 3 | 8 |
| fp32 arrival-order combine + fences | 1 | K/V differs from layer 5 |

At scale (32 prompts, 256 tokens), the fixed-order combine with fences repeats 32/32 in tokens and in every step's logit hash; the fixed-order combine alone repeats 11/32 in tokens and 0 in hashes. Median seconds per 256-token run: stock 0.428, fixed-order combine 0.420, with fences 0.466. The order mechanism is real and its fix works, but only with the fences, and the 9% cost comes from them; that is over the 2% target. Disabling L1 caching of global loads (`-dlcm=cg`) changes nothing.

**MPK.** The A100 nondeterminism at the pinned build was the lm_head epilogue overrun (section 6). Before the fix, every first divergence had a branch token in the A100's overwrite band (token ids 1600k to 1600k + 63), against about 2% at the older build. After the fix, repeats on the A100 are 8/8 in all four, on Qwen3-1.7B and Qwen3-8B.

The pinned build on the H100 is nondeterministic too, on near-ties, and Hopper uses a different linear kernel. Its cause is not identified, so on this GPU a difference between variants cannot be separated from run-to-run noise.

## 4. Speculative decoding vs plain decoding

Prompt-lookup speculative decoding against plain decoding on the same build (the older one), 64 prompts on the A100 and 32 on the H100, by draft length k:

| GPU | Model | k = 1 | k = 3 | k = 5 | Median fp32 margin |
|---|---|---|---|---|---|
| A100 | Qwen3-1.7B | 2/64 | 2/64 | 1/64 | 0.22 to 0.25 |
| A100 | Qwen3-0.6B | 0/64 | 0/64 | 0/64 | 0.13 to 0.15 |
| H100 | Qwen3-1.7B | | 0/32 | 0/32 | 0.23 to 0.28 |

Repeats are 8/8 identical on every GPU, so these are real numerical differences. k = 7 is broken at this build (the norm_linear eight-row path, section 6) and is excluded.

**Never-accept control.** A variant that rejects every draft keeps only row 0 of the (k+1)-row verify graph: plain decoding semantics through the verify graph. Speculative decoding and its never-accept twin leave plain decoding at the same position, with the same token, in 51 to 53 of 64 prompts (1.7B) and 57 to 59 (0.6B). At k = 1 the never-accept variant already differs from plain decoding (3/64 exact), so one extra row changes the kept row.

**Where the dependence on the number of rows is (row-invariance check).** Each linear task of both decode graphs runs alone, with the template parameters MPK generates, at 1 to 8 rows (experiments/mpk/row_invariance). O-proj and the down-projection give row 0 the same bits at every row count; the three norm_linear tasks do for 1 to 7 rows. The linear layers are therefore not the cause for k ≤ 6. That leaves the verify attention, whose arithmetic for a row depends on how many query rows it processes.

Accepted drafts add one more source. They come from rows ≥ 1, and with 2 to 5 rows norm_linear's partial tail atom (lm_head columns 1536 to 1599 of each 1600-column task) gives those rows wrong values. On prompts of at least 64 tokens, every large-margin speculative divergence (19 of 19) has its branch token there.

**The fix: row-invariant verify, then lowest-index argmax ties.** Row-invariant verify (experiments/mpk/patches-3b0132d-ablation/m2_row_invariant.patch, opt-in) runs the verify attention's query tokens through the decode attention one at a time, in order, and picks a norm_linear atom size with no tail. argmax_lowest_index.patch sends argmax ties to the lowest token id.

| Variant (A100, 64 prompts), token-identical to plain decoding | Qwen3-1.7B | Qwen3-0.6B | 1.7B ms/token | 0.6B ms/token |
|---|---|---|---|---|
| plain decoding | | | 5.36 | 3.60 |
| plain decoding, no tail atom | 64/64 | 64/64 | 5.38 | 3.51 |
| speculative, k = 3 | 2/64 | 0/64 | 4.29 | 2.69 |
| speculative, k = 3, no tail atom | 2/64 | 0/64 | 4.31 | 2.66 |
| row-invariant verify, k = 1 | 27/64 | 21/64 | 5.03 | 3.36 |
| row-invariant verify, k = 3 | 22/64 | 10/64 | 5.62 | 3.74 |
| row-invariant verify, k = 5 | 23/64 | 9/64 | 6.92 | 4.39 |
| row-invariant verify, k = 3, never accept | 22/64 | 10/64 | 9.42 | 7.28 |
| plain decoding with lowest-index ties | 14/64 | 3/64 | 5.35 | 3.62 |
| row-invariant verify + lowest-index ties, k = 1 / 3 / 5, vs plain decoding with the same tie rule | 64/64 each | 64/64 each | 5.04 / 5.69 / 7.19 | 3.42 / 3.89 / 4.25 |

![Parity against cost](figures/parity_cost.png)

1. With row-invariant verify, speculative decoding and its never-accept twin are token-identical on 64/64 prompts for both models: accepting drafts no longer changes anything.
2. Exact match with plain decoding goes from 0 to 3 of 64 to 9 to 27 of 64, and the median first divergence moves from 50 to 88 tokens to 140 to 242.
3. What remains still depends on k (the k = 1 and k = 3 runs differ from each other on roughly a third of prompts for 1.7B and two thirds for 0.6B) and is as common on long prompts as on short ones. The kernels of plain and speculative decoding then differ only in the batch size of tasks already shown row-invariant, and in the argmax. The argmax splits the vocabulary into chunks whose size grows with the row count (1600, 3200, 6400 columns), and its warp reduction keeps its own candidate on an exact tie, so which token wins a bf16 tie depends on the chunking. With ties sent to the lowest token id, speculative decoding at k = 1, 3 and 5 is token-identical to plain decoding with the same tie rule on 64/64 prompts for both models. The tie rule alone matches stock plain decoding on 14/64 (1.7B) and 3/64 (0.6B): it changes which of two equal logits wins, not the model.
4. Cost: the tie rule itself costs nothing. Against unmodified speculative decoding, row-invariant verify costs 5 to 7% at k = 1 and 33 to 45% at k = 3; at k = 1 it keeps a 5 to 6% speedup over plain decoding, so it meets the 15% target only at k = 1. The cost is the attention: running k + 1 query tokens one after another gives up the verify kernel's parallelism over rows.

Removing the tail atom alone changes nothing at batch size 1, as designed, and removes only the tail atom's large-margin divergences.

A standalone check of the verify kernel against the decode kernel is closed without a result: the standalone extend wrapper at the older build returns values off by up to 1e38, or NaN, in upstream's own test as in ours, with zero memcheck errors. The row-invariance check and row-invariant verify answer the same question.

**Attention tiling.** The tiling mechanism shows directly at the pinned build after the fixes, where both Amperes are deterministic. Changing only the attention tiling changes the output: split-KV vs plain decoding is 3/64 exact on the A40 and on the A100, and the 32×64 tile (A100 only) 2/64. All of these divergences are near-ties (median margin 0.13 to 0.14).

**Batch position (pinned build, after the fixes, A40).** With 2, 4 or 8 identical requests in a batch, row 0 equals single-request decoding bit for bit (16/16 at every size). The other rows match it on 7 to 9 of 16 prompts, always on near-ties, and a row's result depends on its index, not on the batch size: row 1 is the same at batch 2, 4 and 8, and row 7 matches row 0 on 16/16. MPK on Ampere is run-to-run deterministic but not batch-invariant.

Hugging Face Transformers on the A40 behaves the same way. No verify row is bit-identical to its decode row, even in fp32. bf16 flips the argmax in 0.7 to 1.4% of rows, fp32 in none.

## 5. Length, precision and GPU

1. **Length.** In every comparison above, outputs agree for a median of 31 to 88 tokens and almost never survive 512 tokens. That is a property of greedy decoding: one near-tie flip changes everything after it.
2. **Precision (fp32 agreement).**

| Run | Disagreement with fp32 | Median first disagreement |
|---|---|---|
| Hazy stock (bf16, arrival order) | 1.26% | 43 |
| Hazy, fp32 combine in arrival order | 0.71% | 74.5 |
| Hazy, fixed-order fp32 combine | 0.76% | 49.5 |
| Hazy, fixed-order fp32 combine + fences | 0.78% | 82 |
| MPK pinned build, A40, after the fixes | 0.81% | 78 |
| MPK older build, A100 (includes the short-sequence bug's prompts) | 12.7% | 60 |

fp32 accumulation of the down-projection partials cuts Hazy's disagreement by about 40%, whatever the order; fixed vs arrival order makes no difference to fidelity. Precision sets fidelity and order sets determinism. In Hugging Face Transformers, fp32 removes argmax flips, as the emulator predicted. The older MPK build's rate is dominated by the short-sequence key transform bug. Transformers in bf16 (A40) disagrees with fp32 on 1.12% of tokens for Qwen3-1.7B and 1.00% for Qwen3-8B; MPK at the pinned build on Qwen3-8B (A100) on 0.78%. MPK's fp32-accumulating kernels are closer to fp32 than eager bf16 is.

3. **Cross-GPU.** Older build, plain decoding, A40 vs A100: Qwen3-0.6B 18/64 identical, Qwen3-1.7B 3/64; H100 vs A100 0/32. Pinned build after the fixes, A40 vs A100: 12/64, median first divergence 225. All divergences are near-ties: SM count and per-GPU tiling change the rounding, as expected. Before the fixes, the pinned build's A40 vs A100 comparison was 0/64 with a median margin of 5.96: 43 of its 43 large-margin divergences fell in an overwrite band.

## 6. Bugs found, and what was reported upstream

Reported upstream as [#851](https://github.com/mirage-project/mirage/issues/851), with one fix PR each:

| Bug | Cause | Effect | Issue / PR |
|---|---|---|---|
| **lm_head epilogue overrun** | Ampere CUTLASS linear epilogue masks only the first vector of a partial N tile, so each lm_head task writes 32 to 64 garbage logits past its slice | A100 run-to-run nondeterminism; large-margin errors on the A40; at batch > 1 rows 1 to 3 lose `,` and `.` | [#848](https://github.com/mirage-project/mirage/issues/848) / [#852](https://github.com/mirage-project/mirage/pull/852) |
| **Stale paged-attention layout** | Ampere paged attention reads an old parameter layout, so the page stride is the float bits of 1e-6 | Illegal memory access at batch > 1 | existing [#795](https://github.com/mirage-project/mirage/issues/795) / [#853](https://github.com/mirage-project/mirage/pull/853) |
| **wg_sync trap** | `wg_sync` compiles to `brkpt` below Hopper | Ampere split-KV traps | [#849](https://github.com/mirage-project/mirage/issues/849) / [#854](https://github.com/mirage-project/mirage/pull/854) |
| **Split-KV log-sum-exp race** | Ampere split-KV stores a per-warp partial log-sum-exp | Split-KV output degrades past 256 tokens | [#850](https://github.com/mirage-project/mirage/issues/850) / [#855](https://github.com/mirage-project/mirage/pull/855) |

Found at the older build through the margins:

| Bug | Cause | Effect | At current mirage (12b0502) |
|---|---|---|---|
| **Short-sequence key transform skip** | single_batch_decoding and single_batch_extend apply the key's qk-norm and RoPE in an `else if` after the first-chunk branch, so while the sequence fits in one 64-token KV chunk the new key is stored without them | Every prompt under 64 tokens produces garbage while the sequence is under 64 (8 to 14 of 64 prompts), on the A40, A100 and H100 | Code still present, not reached by the current model builders; filed as [#859](https://github.com/mirage-project/mirage/issues/859) |
| **norm_linear tail atom** | norm_linear's partial tail atom gives rows ≥ 1 wrong values with 2 to 5 rows | Every large-margin speculative divergence on prompts of 64 tokens or more. Clean from 6 rows on the A100, where the atom shrinks to 64 columns, but not on the H100 | Not reachable: Ampere's task header no longer includes norm_linear, and the Qwen3 builder emits a separate rmsnorm and CUTLASS linear |
| **norm_linear eight-row path** | norm_linear at 8 rows on sm_80 takes a `NUM_WARPS_K = 2` path that is wrong and not repeatable | Speculative decoding at k = 7 is broken from the first token | Not reachable, as above |
| **Argmax tie rule** | Ties go to a lane, not the lowest token id (section 4) | The winning token depends on the vocabulary chunking, which changes with the number of rows | Present in the Ampere argmax and the Blackwell sampler; filed as [#858](https://github.com/mirage-project/mirage/issues/858), fixed with a test in [#861](https://github.com/mirage-project/mirage/pull/861). At 12b0502 a tie is not even reliably won by the lowest lane |

Also found, not filed by us:

1. On Hopper, the pinned build's attention codegen has a missing format marker, and its split-KV call puts the page stride in the ROTARY_DIM slot. Upstream PR #828 fixes both; we patched them locally to run on the H100.
2. Prompt-lookup speculative decoding is not connected to the current runtime, on any backend.
3. mirage's own test-mode tests fail at the pinned build after the unified KV cache pool change (#747).
4. At the older build, single_batch_extend's shared memory overflows the A40's budget without a check. At the pinned build, Qwen3-8B fails a shared-memory static_assert in multitoken_paged_attention_32_64 on the A40 (96 KB), so it ran on the A100 only.

Outside MPK (status as of 2026-12-05):

| System | Report | Fix |
|---|---|---|
| Hazy | [#18](https://github.com/HazyResearch/Megakernels/issues/18): decode is not run-to-run deterministic because the down-projection's bf16 `store_add` rounds in arrival order | Patches linked in the issue ([experiments/hazy/patches](../experiments/hazy/patches)) |
| Hazy | [comment on #16](https://github.com/HazyResearch/Megakernels/issues/16#issuecomment-7425276283): independent reproduction of the 9% cost of release/acquire fences, and why fences alone are not enough | |
| Cohere | Not filed: split-K with a bf16 combine is a known trade-off, the fix is a tiling setting rather than a code change, and the length channel (section 7, item 6) is a schedule-policy choice | |

## 7. Cohere megakernel (North Mini Code, H100)

A read-only audit of the source, before any run, found every cross-CTA reduction in the decode kernel and predicted the result below. Only two depend on order: O-proj and the MoE router, each split four ways (split-K 4) with bf16 `store_add` into a zeroed buffer. The dense down-projection (two addends into zero), the LM head, the MoE combine (fp32, fixed order) and the residual sum are order-independent; router top-k and greedy sampling both send ties to the lowest index; every cross-SM handoff has release/acquire fences. Runs used upstream's own prefill and decode with the real checkpoint (experiments/cohere/cohere_repeat.py), on a Modal H100.

**The audit** (`src/decode/megakernel.cuh` at 67d0b9c unless stated; H100, sm_90a, bf16, compiled per batch size 1, 2, 4 or 8):

| Reduction | split-K | Combine | Depends on order? |
|---|---|---|---|
| O-proj → `x_attn` | 4 | TMA bf16 `store_add_async` into a zeroed buffer (line 2213) | **Yes**: four addends rounded in arrival order |
| Router → `router_logits` | 4 | TMA bf16 `store_add_async` into a zeroed row (2282) | **Yes**, and it feeds top-k expert selection |
| Dense down (prefix layer) | 2 | bf16 add into a zeroed buffer | No: 0 + a is exact and a + b = b + a |
| LM head, MoE down | 1 | plain store | No |
| MoE combine (default) | | fp32 over top-k in k order, one bf16 rounding | No (the opt-in `--moe-combine-atomic-tma` arm is order-dependent) |
| Residual + RMSNorm | | fp32, fixed order (2873 to 2920) | No |
| Attention split-KV combine | up to 16 | one CTA per (row, KV head) | No for a given split count, but the split count changes with the batch (items 2 and 6) |

Router top-k (2490 to 2515) and greedy sampling (runtime.cu 642 to 818) send ties to the lowest index. `arrive_cross_sm` and `wait_cross_sm` (561 to 640) carry the release and acquire fences that Hazy has commented out, so every cross-SM handoff is ordered. At batch sizes above 1, a token's row inside an expert's GEMM tile comes from an `atomicAdd` on the expert's count (2536), so it can change between runs; that only matters if the MoE GEMM is not row-invariant, and the runs below show it is. `split_k` is a per-op field of the tiling table (schedule.py 603 to 620), which is what makes the single-split mitigation possible without editing the kernel.


| | stock | single-split O-proj and router | fixed tiling |
|---|---|---|---|
| batch-1 relaunches identical to the first run, tokens | 42/128 | 128/128 | 32/32 |
| every step's logit hash identical | 0/128 | 128/128 | 32/32 |
| prefill identical | 128/128 | 128/128 | 32/32 |
| batch of 8, all rows identical to each other | 7/32 prompts | 32/32 | 32/32 |
| batch of 8, a row matches batch 1 | 7 to 10 of 32 | 30/32 for every row | 30/32 for every row |
| ms/token, batch 1 | 4.15 | 4.69 | 4.70 |

The fixed tiling is the single-split setting plus a tiling that does not depend on batch size or context length: MoE prefetch stages 0 at every batch size and 2 attention splits for every row, layer and length (`--variant fixed` in experiments/cohere/cohere_repeat.py).

1. **Determinism.** Stock decode gives a different logit stream on every relaunch from the first step, while prefill never varies. The 86 token divergences sit at fp32 margins of 0.010 to 0.72 (median 0.11), at the 1.5th percentile of their generation's margins: near-ties. The single-split setting is bitwise deterministic over 32 prompts × 5 runs × 256 tokens at 13% cost, so the two combines are the whole cause. This is Hazy's order problem without Hazy's missing fences, so fixing the order alone is enough.
2. **Batch position.** With the single-split setting, the 8 rows of a batch are identical to each other, so a row's result no longer depends on its index, which MPK on Ampere does not achieve. Two prompts (p03, p06, 261 and 278 tokens) still differ from batch 1, and making the decode tiling batch-independent does not change that: with the fixed tiling the same two differ, with logits different from the first decode step. The decode kernel is not the cause: the speculative runs below decode at batch 2, 4 and 8 from a batch-1 prefill and match batch 1 bit for bit on all 32 prompts, p03 and p06 included. The difference is in the batch-8 prefill (the torch/Triton path), which is outside the megakernel.
3. **Verify vs decode.** The engine's only multi-token path is its torch/Triton prefill, so speculative decoding here would verify on it. Teacher-forced on the stock run's tokens, its argmax equals the megakernel's token at 98.7% of positions (all positions on 9/32 prompts); 77 of 78 mismatches are near-ties, one has margin 2.13.
4. **Expert routing (prefill path).** On four prompts, the prefill path and the megakernel route at least one of the 48 MoE layers differently at about 90% of positions (11% of layer-positions), nearly always one expert at a router-logit gap of about 0.02. Token mismatches carry no more routing differences than other positions; the largest mismatch in that run (margin 1.02) had 17 layers routed differently, the 96th percentile. The single-split setting changes neither the routing differences nor the mismatch rate: determinism and verify/decode parity are separate properties here too.
5. **Verify inside the megakernel: exact parity.** Speculative decoding does not have to verify on the prefill path. experiments/cohere/cohere_spec.py verifies k prompt-lookup drafts in one batch-(k+1) launch of the unmodified megakernel: the KV blocks of a batch-1 prefill are rebound into a batch-(k+1) handle, rows 1..k share row 0's page table, and row i decodes position L+i with draft i-1 as input. Attention for every row waits on the per-layer, per-KV-head QKV barrier, which counts every row's QKV tile, so row i reads the K/V that rows < i wrote in the same layer. With the fixed tiling each row computes what plain decode computes at that position.

| 32 prompts, 256 tokens, H100 | k = 1 | k = 3 | k = 7 |
|---|---|---|---|
| fixed tiling: token-identical to plain decoding | 32/32 | 32/32 | 32/32 |
| fixed tiling: every emitted token's logits bitwise identical | 32/32 | 32/32 | 32/32 |
| single-split only: tokens / logits identical | 32/32 / 31/32 | 32/32 / 31/32 | 31/32 / 31/32 |
| accepted drafts per launch | 0.16 | 0.23 | 0.26 |
| ms/token (plain decoding 4.69) | 4.67 | 4.81 | 5.13 |

Plain decoding through the same driver matches upstream's own decode loop bit for bit (2-prompt check). Parity needs both parts: verifying on the decode kernel and a tiling independent of batch size and length; with the single-split setting alone, one prompt's logits differ at every k. Speed depends on acceptance: prompt lookup accepts 0.16 to 0.26 drafts per launch on these chat prompts, so it breaks even at k = 1 and is 3 to 9% slower above it, while on the two prompts of the smoke run with more repetition it is 1.3 to 2.0× faster (2.5 to 3.9 ms/token against 4.9). Unlike MPK's row-invariant verify, parity here costs nothing beyond the fixed tiling, because the megakernel's decode already processes a batch of rows in one launch.

6. **Cross-batch dependence.** Quantamination ([Foerster et al., 2026](https://arxiv.org/abs/2604.26505)) recovers a co-batched user's tokens through per-tensor dynamic activation quantization, whose scale is computed over the whole batch. None of the three megakernels quantizes activations, but any value shared across rows can carry the same information. experiments/cohere/cohere_xbatch.py tests this directly: a probe prompt sits in row 0, the other rows hold neighbour prompts, and row 0's logits are hashed at every decode step. Each row is prefilled at batch 1 into its own row of the batch KV handle (upstream's continuous-batching path), so the batch-variant torch prefill is not involved. 16 probes, batch 2 and 8, 64 tokens; per probe and batch size, the same neighbours twice, 6 sets with the same lengths and other tokens, and 6 sets of other lengths, 3 of them with one row of 1,500 or 3,000 tokens.

| row 0 logits identical to the reference trial | stock | split1 | fixed |
|---|---|---|---|
| same neighbours, rerun | 0/32 | 32/32 | 32/32 |
| other content, same lengths | 0/192 | 192/192 | 192/192 |
| other lengths, longest row under 1K tokens | 0/96 | 96/96 | 96/96 |
| one row past 1K tokens (2K and 4K buckets) | 0/96 | **0/96** | 96/96 |
| probe alone at batch 1 | 0/32 | 32/32 | 32/32 |

Content does not leak: with a deterministic tiling, no change to the other rows' tokens moved a bit of row 0's logits, MoE routing included. Length does: upstream picks one schedule for the whole batch from its longest row's context bucket, and the bucket sets the attention splits, so a co-batched request's logits reveal whether another request is past 1K, 2K or 4K tokens. That is a coarse channel, a few bits per request, but the same kind as Quantamination's, with no quantization. The fixed tiling closes it. Stock decode is too noisy to test (14 distinct logit streams in 14 trials per probe), and an attacker would face the same noise.

7. **Sampling temperature.** experiments/cohere/cohere_spec.py --temps samples with seeded Gumbel-max: the token at output index j is argmax(logits / T + g_j), with g_j drawn from the seed, prompt and j alone. Plain and speculative decoding then share the noise at every index, so accepting a draft that equals its row's perturbed argmax samples exactly what plain decoding samples, and any divergence comes from the logits. 32 prompts, 256 tokens.

| identical text (tokens) | T = 0 | 0.3 | 0.7 | 1.0 |
|---|---|---|---|---|
| stock, run vs rerun | 9/32 | 10/32 | 8/32 | 10/32 |
| stock, median first divergence | 83 | 78 | 78 | 60 |
| split1, speculative (k = 3) vs plain | 32/32 | 31/32 | 32/32 | 31/32 |
| fixed, run vs rerun and speculative vs plain | 32/32 | 32/32 | 32/32 | 32/32 |

The expectation was that sampling would turn the same logit noise into more divergence, since a seeded draw can flip on any token, not only on near-ties. It does not: stock reruns give identical text on 8 to 10 of 32 prompts at every temperature, and the first divergence moves from about 80 to 60 tokens only at T = 1, within the spread of 32 prompts. With nondeterministic logits, about 70% of 256-token generations differ whatever the temperature. With the fixed tiling, speculative sampling is exactly lossless: tokens and every logit hash match plain decoding at every temperature. split1 keeps one prompt's logits different at every temperature, as under greedy decoding (31/32).

![Cohere: cross-batch dependence and temperature](figures/cohere_batch_temp.png)

## 8. Caveats

1. The pinned MPK build's demo decodes to its maximum sequence length (2048) whatever the token limit, so its exact-match columns cover about 1200 to 2000 tokens; survival at 512 tokens covers the protocol's length.
2. 11 smoke records were once reused as full-run records. They were rerun and the summaries regenerated. Only one headline number moved: the older build's 1.7B cross-GPU result went from 4/64 to 3/64.
3. The Hazy torch baseline reused megakernel KV state, and mirage's test mode is broken at the pinned build, so neither is reported.
4. The older build's speculative-decoding numbers include the short-sequence bug's prompts on both sides of each comparison. The bug is deterministic, so determinism results stand, and the margin statements in section 4 are for prompts of at least 64 tokens.
5. One model family per system (Qwen3 on MPK, Llama-3.2-1B on Hazy, North Mini Code on Cohere), one prompt set, and greedy decoding everywhere except the Cohere temperature sweep. Qwen3-8B ran plain decoding on the A100 only. Cohere ran on one H100 with 32 prompts and no fp32 reference model, so it has no fp32 agreement number.
6. The measure differs by system. Hazy and Cohere decode one launch per step from Python, so every step's logits are hashed (bf16 bits for Cohere, the raw buffer for Hazy). MPK's demo runs the whole generation in one persistent launch and returns only tokens, so its determinism and verify results are token-level, with fp32 margins computed afterwards. Logits could differ without flipping a token; over 512 greedy tokens that is unlikely to go unseen, but token identity is not proof of bitwise equality.
7. The cross-batch test covers the Cohere megakernel only, bf16 weights and activations, 16 probes and 64 decode steps. It does not test Quantamination's own mechanism, which needs an activation-quantization path none of the three megakernels has.
8. GPU time on Modal cost about $38 in total.

## 9. Future work

1. **Cheaper Hazy determinism.** The fixed-order combine with fences costs 9%, over the 2% target, and the cost comes from the fences. Narrower fences, or a combine that does not need a cross-SM handoff, may close the gap.
2. **Cheaper MPK parity beyond one draft token.** Row-invariant verify costs 33 to 45% at k = 3 because it runs the verify attention one query row at a time. A row-invariant attention kernel that keeps the parallelism over rows is the missing piece.
3. **MPK on the H100.** The pinned build is nondeterministic on near-ties on Hopper and the cause is not identified, so row-invariant verify has not been tested there.
4. **MPK batch position.** A row's result depends on its index in the batch on Ampere. The cause was measured but no fix was tried.
5. **norm_linear on current mirage.** The tail atom and eight-row path bugs are not reachable at 12b0502; they need retesting if norm_linear returns to the Ampere build.
6. **Upstream.** The mirage fix PRs (#852 to #855, #861) are open; their results should be rechecked once merged.
7. **Quantamination in a megakernel.** A megakernel with fp8 or int8 activations (per-tensor dynamic scales) would test the paper's mechanism inside a persistent kernel, where the scale reduction is itself a cross-CTA reduction with an order.
8. **Closing the length channel upstream.** Choosing the Cohere attention schedule per row rather than from the batch's longest row, or with fixed splits as the fixed tiling does, removes the length leak; the cost at long contexts was not measured.
