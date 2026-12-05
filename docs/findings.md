# Findings

Draft of 2026-12-05. Every number here is taken from [run_log.md](run_log.md), where each one has its job ids and result paths. The E1 extension on the A100, the M2 mitigation with the argmax tie-break, the Hazy race fix, E5 and a third system, the Cohere megakernel (section 7), are in. Hypotheses and pass criteria are as defined in [plan.md](plan.md) section 5 and [evaluation.md](evaluation.md) section 6.

## 1. Bottom line

| Hypothesis | Verdict | One-line reason |
|---|---|---|
| H1: Hazy is not run-to-run deterministic, because of bf16 store_add order, and a fixed-order fp32 combine fixes it at under 2% | Supported, but the fix needs a second part and costs 9% | 20 of 20 launches give distinct logit streams on every prompt. The fixed-order combine (M1) alone leaves 8 of 10 relaunches distinct; with release/acquire fences on the global barrier handoffs added, 32 of 32 prompts repeat bit for bit in tokens and logits, at 9% latency |
| H2: MPK spec decode differs from MPK plain decode, mainly because of the attention kernel switch | Supported, once two MPK bugs are separated out | 0 to 3% exact match at every k, on near-ties. The linear tasks give row 0 the same bits for 1 to 7 rows, so the row-count dependence is in the verify attention. Acceptance adds differences only through a norm_linear bug (bug 6) |
| H3: one attention path for verify and decode restores parity at under 15% overhead | Supported at k = 1; parity holds at every k but costs more | M2 (verify attention run as decode, row by row, bug 6 avoided, argmax ties to the lowest token id) makes spec decode at k = 1, 3 and 5 token-identical to plain decode on 64/64 prompts, for both models. Cost over plain spec decode: 5 to 7% at k = 1, 33 to 45% at k = 3 |
| H4: divergence grows with length and is worst for bf16 accumulation | Supported for precision | Per-token disagreement with fp32 on the run's own prefix: Hazy bf16 combine 1.26%, fp32 combine 0.71 to 0.78%, MPK ed771bd 0.81%. fp32 accumulation removes about 40% of the disagreement; fixed vs arrival order changes determinism, not fidelity |

Two findings fall outside H1 to H4 and matter as much:

1. **MPK has correctness bugs that look like numerical divergence.** Four at ed771bd on Ampere, fixed and reported upstream (section 6). Three more at 3b0132d (bugs 5 to 7), found because their fp32 margins are large where rounding gives near-ties. Before any parity claim, margins have to separate faults from rounding.
2. **Determinism and fidelity are independent**, as the emulator predicted. mirage 3b0132d on the A40, A100 and H100, and ed771bd on both Amperes after the lm_head fix, are bitwise run-to-run deterministic. Yet their outputs still differ across GPUs, between plain and spec decode, between batch rows and between attention tilings. With the bugs excluded, every one of those differences sits on a near-tie.
3. **The same mechanism recurs in a third, independently written megakernel.** Cohere's kernel fixes Hazy's missing fences but keeps arrival-order bf16 split-K combines, including on the MoE router logits. Reading the code predicted the cause exactly, and a one-line tiling change (split-K 1 for those two GEMMs) makes decode bitwise deterministic at 12.5% (section 7).

## 2. What ran

| System | Build | GPUs | Model | Notes |
|---|---|---|---|---|
| MPK | mirage 3b0132d (2025-09-23), last commit before MODE_OFFLINE | A40, A100, H100 | Qwen3-0.6B, Qwen3-1.7B | The only build where prompt-lookup spec decode works. On the A40 spec decode does not fit in shared memory, so E1 ran on the A100 and H100 |
| MPK | mirage ed771bd (pinned) | A40, A100, H100 | Qwen3-1.7B, Qwen3-8B (A100) | Plain decode only: prompt lookup is not connected to the MODE_OFFLINE runtime on any backend. Ampere bug fixes and two Hopper codegen patches applied. Qwen3-8B does not build on the A40 |
| Hazy | 7309cec | H100 | Llama-3.2-1B-Instruct | Latency megakernel. The torch arm reused megakernel KV state and is not used |
| Cohere megakernel | 67d0b9c | H100 | North Mini Code 1.0 (30B MoE, 128 experts, top-8) | Decode-only, derived from Hazy's design; prefill is a separate torch/Triton path. Batch sizes 1 and 8, 32 prompts, 256 tokens |
| Stock HF | transformers | A40, CPU | Llama-3.2-1B, Qwen3-1.7B | Verify(k+1) vs decode(1), bf16 and fp32; fp32 reference for margins and E5 |

Decoding is greedy with 512 new tokens. Exact-match rates carry 95% Wilson intervals in the run log. Every divergence is classified by the fp32 top-2 logit margin at the first differing token (T9). Divergences from rounding sit at margins of about 0.1 to 0.3, at the 1st percentile of their prefix's margins. Faults show margins of several logits, at ordinary positions.

## 3. Run-to-run determinism (RQ1, H1)

| System | GPU | Repeats identical to r0 | Divergence margins |
|---|---|---|---|
| Hazy | H100 | 3 to 10 of 32 prompts per repeat; 20 of 20 distinct logit-hash streams on every prompt | near-ties (median 0.055 to 0.068) |
| Hazy, M1 + race fix (m1rf) | H100 | 32/32 in tokens and every step's logit hash, in every repeat | none |
| MPK 3b0132d | A40, A100, H100 | 8/8 in every repeat | none |
| MPK ed771bd, before the lm_head fix | A40 | 8/8 in all 4 repeats | none |
| MPK ed771bd, before the lm_head fix | A100 | 0 to 2 of 8 | 28 of 28 in the lm_head overwrite band |
| MPK ed771bd, after the lm_head fix | A40 and A100 (Qwen3-1.7B), A100 (Qwen3-8B) | 8/8 in all 4 repeats | none |
| MPK ed771bd | H100 | 1 to 2 of 8 | near-ties (median 0.10) |

**Hazy.** A relaunch of the very same decode step (same token, position and KV cache) gives 10 distinct logit hashes out of 10, with K/V rows differing from layer 1. A read-only audit of the source found two causes:

1. the bf16 store_add of the down-projection partials in arrival order, H1's mechanism, plus an ordering bug only in the base kernel: a down-projection block waits only for its own upgate range, then adds into hidden states that other ranges may still be reading;
2. no producer-to-consumer handoff through the global barrier counters has release/acquire ordering. The authors' fences are commented out at every TMA-store-then-signal, and no consumer has an acquire after its spin.

Each fix alone is not enough:

| Variant (10 relaunches of one step) | Distinct logits | First layer with differing K/V |
|---|---|---|
| base | 10 | 1 |
| fences only (rf) | 10 | 1 |
| fixed-order fp32 combine only (m1) | 8 | 2 |
| m1 + fences (m1rf) | 1 | none |
| fp32 arrival-order combine (fa) | 3 | 8 |
| fa + fences (farf) | 1 | K/V differs from layer 5 |

At scale (32 prompts, 256 tokens), m1rf repeats 32/32 in tokens and in every step's logit hash; m1 alone 11/32 in tokens and 0 in hashes. Median seconds per 256-token run: base 0.428, m1 0.420, m1rf 0.466. So H1's mechanism is real and its mitigation works, but only with the fences, and the 9% cost comes from them. That is over H1's 2% criterion. `-dlcm=cg` (no L1 caching of global loads) changes nothing.

**MPK.** The A100 nondeterminism at ed771bd was the lm_head race (section 6, bug 1). Before the fix, every first divergence had a branch token in the A100's overwrite band (token ids 1600k to 1600k + 63), against about 2% for 3b0132d. After the fix, A100 ns_rep is 8/8 in all four repeats, on Qwen3-1.7B and Qwen3-8B.

ed771bd on the H100 is nondeterministic too, but on near-ties, and Hopper uses a different linear kernel. Its cause is not identified. On this GPU a variant-vs-ns difference cannot be separated from run-to-run noise.

## 4. Verify vs decode (RQ2 and RQ3, H2 and H3)

E1, prompt-lookup spec decode against plain decode on the same build (3b0132d), 64 prompts on the A100 and 32 on the H100:

| GPU | Model | spec_k1 | spec_k3 | spec_k5 | Median fp32 margin |
|---|---|---|---|---|---|
| A100 | Qwen3-1.7B | 2/64 | 2/64 | 1/64 | 0.22 to 0.25 |
| A100 | Qwen3-0.6B | 0/64 | 0/64 | 0/64 | 0.13 to 0.15 |
| H100 | Qwen3-1.7B | | 0/32 | 0/32 | 0.23 to 0.28 |

The noise floor is 8/8 identical on every GPU, so these are real numerical differences. k = 7 is broken at 3b0132d (bug 7) and is excluded.

**Never-accept arms.** spec_k*_nacc rejects every draft, so only row 0 of the k+1-row graph is kept: plain decode semantics through the verify graph. Spec decode and its never-accept twin leave plain decode at the same position, with the same token, in 51 to 53 of 64 prompts (1.7B) and 57 to 59 (0.6B). k = 1 never-accept already differs from plain decode (3/64 exact), so one extra row changes the kept row.

**Where the row-count dependence is.** experiments/mpk/row_invariance runs each linear task of both decode graphs alone, with the template parameters MPK generates, at 1 to 8 rows. o-proj and down projection give row 0 the same bits at every row count; the three norm_linear tasks do for 1 to 7 rows (8 rows is bug 7). The linear layers are therefore not the cause for k ≤ 6. That leaves the verify attention, single_batch_extend, whose arithmetic for a row depends on how many query rows it processes. This corrects the previous draft, which read the never-accept result as the linear layers contributing.

Accepted drafts add one more source. They come from rows ≥ 1, and with 2 to 5 rows norm_linear's partial tail atom (lm_head columns 1536 to 1599 of each 1600-column task) gives those rows wrong values (bug 6). On prompts of at least 64 tokens, every large-margin spec divergence (19 of 19) has its branch token there.

**M2, the mitigation.** An opt-in patch (experiments/mpk/patches-3b0132d-ablation/m2_row_invariant.patch) runs the verify attention's query tokens through the decode attention one at a time, in order, and picks a norm_linear atom size with no tail; argmax_lowest_index.patch adds the tie rule of item 3 (the m2am arms):

| Arm (A100, 64 prompts) | Qwen3-1.7B vs ns | Qwen3-0.6B vs ns | 1.7B ms/token | 0.6B ms/token |
|---|---|---|---|---|
| ns | | | 5.36 | 3.60 |
| ns_nt (no tail atom) | 64/64 | 64/64 | 5.38 | 3.51 |
| spec_k3 | 2/64 | 0/64 | 4.29 | 2.69 |
| spec_k3_nt | 2/64 | 0/64 | 4.31 | 2.66 |
| spec_k1_m2 | 27/64 | 21/64 | 5.03 | 3.36 |
| spec_k3_m2 | 22/64 | 10/64 | 5.62 | 3.74 |
| spec_k5_m2 | 23/64 | 9/64 | 6.92 | 4.39 |
| spec_k3_nacc_m2 | 22/64 | 10/64 | 9.42 | 7.28 |
| ns_am (lowest-index argmax ties) | 14/64 | 3/64 | 5.35 | 3.62 |
| spec_k1/k3/k5_m2am vs ns_am | 64/64 each | 64/64 each | 5.04 / 5.69 / 7.19 | 3.42 / 3.89 / 4.25 |

1. With M2, spec decode and its never-accept twin are token-identical on 64/64 prompts for both models: acceptance no longer changes anything.
2. Exact match with plain decode goes from 0 to 3 of 64 to 9 to 27 of 64, and the median first divergence moves from 50 to 88 tokens to 140 to 242.
3. The remaining differences still depend on k (the k = 1 and k = 3 M2 runs differ from each other on roughly a third of prompts for 1.7B and two thirds for 0.6B) and are as common on prompts of 64 tokens or more as on shorter ones. The kernel templates of ns and the spec graphs differ only in the batch size of the tasks already shown row-invariant, and in the argmax. The argmax splits the vocabulary into chunks whose size grows with the row count (1600, 3200, 6400 columns), and its warp reduction keeps its own lane on an exact tie, so which token wins a bf16 tie depends on the chunking. With ties sent to the lowest token id (argmax_lowest_index.patch), spec_k1_m2am, spec_k3_m2am and spec_k5_m2am are token-identical to ns_am, plain decode with the same tie rule, on 64/64 prompts for both models. ns_am itself matches stock ns on 14/64 (1.7B) and 3/64 (0.6B): the tie rule changes which of two equal logits wins, not the model.
4. Cost, median ms per token with the tie-break (1.7B / 0.6B): ns_am 5.35 / 3.62, spec_k1_m2am 5.04 / 3.42, spec_k3_m2am 5.69 / 3.89, spec_k5_m2am 7.19 / 4.25. The tie-break itself costs nothing (ns_am vs ns). Against plain spec decode, M2 costs 5 to 7% at k = 1 and 33 to 45% at k = 3; at k = 1 it keeps a 5 to 6% speedup over plain decode. Against H3's 15% criterion, M2 passes only at k = 1. The cost is the attention: running k + 1 query tokens one after another gives up the verify kernel's parallelism over rows.

The tail-atom change alone (ns_nt, spec_k3_nt) changes nothing at B = 1, as designed, and fixes only bug 6's large-margin divergences.

The kernel-level check E2 (verify kernel vs decode kernel, standalone) is closed without a result. The standalone extend wrapper at 3b0132d returns values off by up to 1e38, or NaN, in upstream's own test as in ours, with zero memcheck errors. The row-invariance harness and M2 answer the question E2 was meant to answer.

The KV-tile mechanism behind H2 shows directly on ed771bd after the fix, where both Amperes are deterministic. Changing only the attention tiling changes the output: split KV vs plain decode is 3/64 exact on the A40 and on the A100, and the 32_64 tile (ns_T16, A100 only) is 2/64. All of these divergences are near-ties (median margin 0.13 to 0.14).

**Batch position (ed771bd, after the fix, A40).** With 2, 4 or 8 identical requests in a batch, row 0 equals single-request decode bit for bit (16/16 at every size). The other rows match it on 7 to 9 of 16 prompts, always on near-ties, and a row's result depends on its index, not on the batch size: row 1 is the same at B = 2, 4 and 8, and row 7 matches row 0 on 16/16. MPK on Ampere is run-to-run deterministic but not batch invariant.

Stock HF on the A40 behaves the same way. No verify row is bit-identical to its decode row, even in fp32. bf16 flips the argmax in 0.7 to 1.4% of rows, and fp32 in none.

## 5. Length, precision and GPU (H4 and E2b)

1. **Length.** In every comparison above, outputs agree for a median of 31 to 88 tokens and almost never survive 512 tokens. That is a property of greedy decoding: one near-tie flip changes everything after it. The protocol's survival curves are in the summaries but add little beyond the first-divergence position.
2. **Precision (E5).** Each run's tokens are scored against an fp32 eager model on the run's own prefix, so one flip does not change later positions:

| Run | Disagreement with fp32 | Median first disagreement |
|---|---|---|
| Hazy base (bf16, arrival order) | 1.26% | 43 |
| Hazy fa (fp32, arrival order) | 0.71% | 74.5 |
| Hazy m1 (fp32, fixed order) | 0.76% | 49.5 |
| Hazy m1rf (fp32, fixed order, fences) | 0.78% | 82 |
| MPK ed771bd A40, after the lm_head fix | 0.81% | 78 |
| MPK 3b0132d A100 (includes the bug 5 prompts) | 12.7% | 60 |

fp32 accumulation of the down-projection partials cuts Hazy's disagreement by about 40%, whatever the order; fixed vs arrival order makes no difference to fidelity. Precision sets fidelity and order sets determinism. On stock HF, fp32 removes argmax flips, as the emulator predicted. 3b0132d's rate is dominated by bug 5. Stock HF in bf16 (torch arm, A40) disagrees with fp32 on 1.12% of tokens for Qwen3-1.7B and 1.00% for Qwen3-8B; MPK ed771bd on Qwen3-8B (A100) on 0.78%. MPK's fp32-accumulating kernels are closer to fp32 than eager bf16 is.
3. **Cross-GPU.** 3b0132d plain decode, A40 vs A100: Qwen3-0.6B 18/64 identical, Qwen3-1.7B 3/64, H100 vs A100 0/32. ed771bd after the fix, A40 vs A100: 12/64, median first divergence 225. All divergences are near-ties. SM count and per-GPU tiling change the rounding, as expected. Before the fix, ed771bd A40 vs A100 was 0/64 with a median margin of 5.96: 43 of its 43 large-margin divergences fell in an overwrite band.

## 6. Bugs found in MPK

Reported upstream as [#851](https://github.com/mirage-project/mirage/issues/851), with one fix PR each.

| # | Bug | Effect | Issue / PR |
|---|---|---|---|
| 1 | Ampere CUTLASS linear epilogue masks only the first vector of a partial N tile, so each lm_head task writes 32 to 64 garbage logits past its slice | A100 run-to-run nondeterminism; large-margin errors on the A40; at B > 1 rows 1 to 3 lose `,` and `.` | [#848](https://github.com/mirage-project/mirage/issues/848) / [#852](https://github.com/mirage-project/mirage/pull/852) |
| 2 | Ampere paged attention reads a stale parameter layout, so the page stride is the float bits of 1e-6 | Illegal memory access at B > 1 | existing [#795](https://github.com/mirage-project/mirage/issues/795) / [#853](https://github.com/mirage-project/mirage/pull/853) |
| 3 | `wg_sync` compiles to `brkpt` below Hopper | Ampere split-KV traps | [#849](https://github.com/mirage-project/mirage/issues/849) / [#854](https://github.com/mirage-project/mirage/pull/854) |
| 4 | Ampere split-KV stores a per-warp partial log-sum-exp | Split-KV output degrades past 256 tokens | [#850](https://github.com/mirage-project/mirage/issues/850) / [#855](https://github.com/mirage-project/mirage/pull/855) |

Found at 3b0132d through the margins, not filed:

| # | Bug | Effect |
|---|---|---|
| 5 | single_batch_decoding and single_batch_extend apply the K-side qk-norm and RoPE in an `else if` after the first-chunk branch, so while the sequence fits in one 64-token KV chunk the new key is stored without them | Every prompt under 64 tokens produces garbage while the sequence is under 64 (8 to 14 of 64 prompts), on the A40, A100 and H100. The same branch structure is in current mirage's tasks/ampere/single_batch_decoding.cuh |
| 6 | norm_linear's partial tail atom gives rows ≥ 1 wrong values with 2 to 5 rows | Every large-margin spec divergence on prompts of 64 tokens or more. Clean from 6 rows on the A100, where the atom shrinks to 64 columns, but not on the H100 |
| 7 | norm_linear at 8 rows on sm_80 takes a NUM_WARPS_K = 2 path that is wrong and not repeatable | k = 7 spec decode is broken from the first token |

Also found, but not filed by us:

1. On Hopper, ed771bd's attention codegen has a missing format marker, and its split-KV call puts the page stride in the ROTARY_DIM slot. Upstream PR #828 fixes both. We patched them locally to run the H100 arms.
2. Prompt-lookup spec decode is not connected to the MODE_OFFLINE runtime, on any backend.
3. mirage's own test-mode tests fail at ed771bd after the unified KV cache pool change (#747).
4. At 3b0132d, single_batch_extend's shared memory overflows the A40's budget without a check. At ed771bd, Qwen3-8B fails a shared-memory static_assert in multitoken_paged_attention_32_64 on the A40 (96 KB), so it ran on the A100 only.
5. The argmax tie-break (section 4) is still in current mirage's Ampere argmax and in the Blackwell sampler. Any argmax that splits the vocabulary by a row-dependent chunk size needs an explicit lowest-index rule for spec decode to be able to match plain decode.

## 7. Cohere megakernel (North Mini Code, H100)

A read-only audit ([cohere_audit.md](cohere_audit.md)) found every cross-CTA reduction in the decode kernel. Only two depend on order: O-proj and the MoE router, each split-K 4 with bf16 `store_add` into a zeroed buffer. The dense down-projection (two addends into zero), the LM head, the MoE combine (fp32, fixed order) and the residual sum are order-independent; router top-k and greedy sampling both send ties to the lowest index; every cross-SM handoff has release/acquire fences. Runs used upstream's own prefill and decode with the real checkpoint (experiments/cohere/cohere_repeat.py), on a Modal H100.

| | stock | split1 (split-K 1 for O-proj and router) |
|---|---|---|
| batch-1 relaunches identical to r0, tokens | 42/128 | 128/128 |
| every step's logit hash identical | 0/128 | 128/128 |
| prefill identical | 128/128 | 128/128 |
| batch of 8, all rows identical to each other | 7/32 prompts | 32/32 |
| batch of 8, a row matches batch 1 | 7 to 10 of 32 | 30/32 for every row |
| ms/token, batch 1 | 4.15 | 4.69 |

1. **Determinism.** Stock decode gives a different logit stream on every relaunch from the first step, while prefill never varies. The 86 token divergences sit at fp32 margins of 0.010 to 0.72 (median 0.11), at the 1.5th percentile of their generation's margins: near-ties. split1 is bitwise deterministic over 32 prompts x 5 runs x 256 tokens at 12.5% cost, so the two combines are the whole cause. This is H1's mechanism without H1's second half: the fences Hazy lacked are already here, so fixing the order alone is enough.
2. **Batch position.** With split1, the 8 rows of a batch are identical to each other, so a row's result no longer depends on its index, which MPK on Ampere does not achieve. The two prompts that still differ from batch 1 come from the batch-8 tiling (MoE prefetch stages and attention splits change with batch size): one at margin 0.060, one not classified.
3. **Verify vs decode.** The engine's only multi-token path is the torch/Triton prefill, so speculative decoding here would verify on it. Teacher-forced on the stock run's tokens, its argmax equals the megakernel's token at 98.7% of positions (9/32 prompts everywhere); 77 of 78 mismatches are near-ties, one has margin 2.13.
4. **Expert routing.** On four prompts, the prefill path and the megakernel route at least one of the 48 MoE layers differently at about 90% of positions (11% of layer-positions), nearly always one expert at a router-logit gap of about 0.02. Token mismatches carry no more routing differences than other positions; the largest mismatch in that run (margin 1.02) had 17 layers routed differently, the 96th percentile. split1 changes neither the routing differences nor the mismatch rate: determinism and verify/decode parity are separate properties here too.

## 8. Pending

Bugs 6 and 7 against current mirage (12b0502): the row-invariance harness now builds there, jobs queued. Current Ampere norm_linear is the 3b0132d kernel unchanged apart from the name of the shared-memory constant.

## 9. Caveats

1. ed771bd's demo decodes to max_seq_length (2048) whatever the token limit, so its exact-match columns cover about 1200 to 2000 tokens. Survival at 512 covers the protocol's length.
2. 11 smoke records were once reused as full-run records. They were rerun and the summaries regenerated. Only one headline number moved: 3b0132d 1.7B cross-GPU went from 4/64 to 3/64.
3. The Hazy torch arm and every ed771bd number from test mode (T5 at ed771bd) are invalid and not reported.
4. The 3b0132d E1 numbers include the bug 5 prompts on both sides of each comparison. The bug is deterministic, so determinism results stand, and the margin statements in section 4 are for prompts of at least 64 tokens.
5. One model family per system (Qwen3 on MPK, Llama-3.2-1B on Hazy, North Mini Code on Cohere), one prompt set and greedy decoding only. Qwen3-8B ran plain decode determinism only. Qwen3-8B ran on the A100 only; Cohere ran on one H100 and 32 prompts, with no fp32 reference model, so it has no E5 number.
6. Modal spend is about $27, under the cap raised to $35 for the Cohere runs.
