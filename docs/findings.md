# Findings

Draft of 2026-12-02. Every number here is taken from [run_log.md](run_log.md), where each one has its job ids and result paths. The post-fix Ampere reruns (results/mpk_lmfix) are in. Items marked **pending** wait on the E1 extension on the A100 (section 7). Hypotheses and pass criteria are as defined in [plan.md](plan.md) section 5 and [evaluation.md](evaluation.md) section 6.

## 1. Bottom line

| Hypothesis | Verdict | One-line reason |
|---|---|---|
| H1: Hazy is not run-to-run deterministic, because of bf16 store_add order, and a fixed-order fp32 combine fixes it at under 2% | First part supported, second part rejected | 20 of 20 launches give distinct logit streams on every prompt. The fixed-order combine (M1) reduces but does not remove the nondeterminism |
| H2: MPK spec decode differs from MPK plain decode, mainly because of the attention kernel switch | Divergence supported, mechanism rejected | 0 to 3% exact match at every k, on near-ties. Sharing the attention kernel does not bring spec closer; the k+1-row graph as a whole changes the kept row. Attention tiling alone also changes the output (split KV 3/64), so it is one contributor among several |
| H3: one attention path for verify and decode restores parity at under 15% overhead | Rejected for attention alone | Decode through the verify attention kernel costs 8% but matches neither plain decode nor spec (0/32 both). M2 (row-replicated matvec) was not built |
| H4: divergence grows with length and is worst for bf16 accumulation | Partly tested | Precision effect holds on stock HF (fp32 0 argmax flips, bf16 0.7 to 1.4%). The megakernel E5 sweep over accumulation precision was not run |

Two findings fall outside H1 to H4 and matter as much:

1. **MPK on Ampere at ed771bd has four correctness bugs**, which we fixed and reported upstream (section 6). The lm_head bug explains every Ampere result that looked like a fault: the A100's run-to-run nondeterminism, the large-margin disagreements with fp32 on the A40, and the batch-4 rows switching to Chinese punctuation.
2. **Determinism and fidelity are independent**, as the emulator predicted. mirage 3b0132d on the A40, A100 and H100, and ed771bd on both Amperes after the lm_head fix, are bitwise run-to-run deterministic. Yet their outputs still differ across GPUs, between plain and spec decode, between batch rows and between attention tilings. After the fix, every one of those differences sits on a near-tie: no first divergence in any comparison has an fp32 margin above 0.5.

## 2. What ran

| System | Build | GPUs | Model | Notes |
|---|---|---|---|---|
| MPK | mirage 3b0132d (2025-09-23), last commit before MODE_OFFLINE | A40, A100, H100 | Qwen3-0.6B, Qwen3-1.7B | The only build where prompt-lookup spec decode works. On the A40 spec decode does not fit in shared memory, so E1 ran on the A100 and H100 |
| MPK | mirage ed771bd (pinned) | A40, A100, H100 | Qwen3-1.7B | Plain decode only: prompt lookup is not connected to the MODE_OFFLINE runtime on any backend. Ampere bug fixes and two Hopper codegen patches applied |
| Hazy | 7309cec | H100 | Llama-3.2-1B-Instruct | Latency megakernel. The torch arm reused megakernel KV state and is not used |
| Stock HF | transformers | A40 | Llama-3.2-1B, Qwen3-1.7B | Verify(k+1) vs decode(1), bf16 and fp32 |

Decoding is greedy with 512 new tokens. Exact-match rates carry 95% Wilson intervals in the run log. Every divergence is classified by the fp32 top-2 logit margin at the first differing token (T9). Divergences from rounding sit at margins of about 0.1 to 0.3, at the 1st percentile of their prefix's margins. Faults show margins of several logits, at ordinary positions.

## 3. Run-to-run determinism (RQ1, H1)

| System | GPU | Repeats identical to r0 | Divergence margins |
|---|---|---|---|
| Hazy | H100 | 3 to 10 of 32 prompts per repeat; 20 of 20 distinct logit-hash streams on every prompt | near-ties (median 0.055 to 0.068) |
| MPK 3b0132d | A40, A100, H100 | 8/8 in every repeat | none |
| MPK ed771bd, before the lm_head fix | A40 | 8/8 in all 4 repeats | none |
| MPK ed771bd, before the lm_head fix | A100 | 0 to 2 of 8 | 28 of 28 in the lm_head overwrite band |
| MPK ed771bd, after the lm_head fix | A40 and A100 | 8/8 in all 4 repeats, on both | none |
| MPK ed771bd | H100 | 1 to 2 of 8 | near-ties (median 0.10) |

**Hazy.** A relaunch of the very same decode step (same token, position and KV cache) gives 10 distinct logit hashes out of 10, and the K/V rows differ from layer 1. That fits H1's bf16 store_add arrival order in the down projection. M1, a fixed-order fp32 combine of the four down-projection partials, is active and reduces this to 7 or 8 distinct out of 10, with one hash recurring. A remaining race is the likely cause. Keeping global loads out of L1 (`-dlcm=cg`) changes nothing, so stale L1 lines are ruled out. The source audit found no other cross-SM floating-point accumulation. The full M1 run and its latency cost were not measured, because a still-nondeterministic M1 cannot answer H1's second part.

**MPK.** The A100 nondeterminism at ed771bd was the lm_head race (section 6, bug 1). Before the fix, every first divergence had a branch token in the A100's overwrite band (token ids 1600k to 1600k + 63), against about 2% for 3b0132d. After the fix, A100 ns_rep is 8/8 in all four repeats.

ed771bd on the H100 is nondeterministic too, but on near-ties, and Hopper uses a different linear kernel. Its cause is not identified. On this GPU a variant-vs-ns difference cannot be separated from run-to-run noise.

## 4. Verify vs decode (RQ2 and RQ3, H2 and H3)

E1, prompt-lookup spec decode against plain decode on the same build (3b0132d):

| GPU | Model | spec_k3 vs ns | spec_k5 vs ns | Median first divergence | Median fp32 margin |
|---|---|---|---|---|---|
| A100 | Qwen3-1.7B | 2/64 | 1/64 | 64 / 88 | 0.25 / 0.22 |
| A100 | Qwen3-0.6B | 0/64 | 0/64 | 50.5 | 0.15 / 0.13 |
| H100 | Qwen3-1.7B | 0/32 | 0/32 | 31 | 0.23 / 0.28 |

The noise floor is 8/8 identical on every GPU, so these are real numerical differences. All of them are near-ties. Spec decode does not break the model; it rounds differently.

Two ablations on the H100 locate the difference:

| Arm | What it changes | vs ns | Median first divergence | ms per token |
|---|---|---|---|---|
| ns | plain decode | | | 3.82 |
| ns_ext | plain decode through single_batch_extend, the verify attention kernel | 0/32 | 49 | 4.15 |
| spec_k3 / spec_k5 | prompt-lookup spec decode | 0/32 | 31 | 3.02 / 3.37 |
| spec_k3_nacc / spec_k5_nacc | spec decode with every draft rejected, so only row 0 of the k+1-row graph is kept | 0/32 | 31 | 5.47 / 6.32 |

1. **Draft acceptance is not the cause.** In 28 of 32 prompts (k = 3) and 25 of 32 (k = 5), spec decode leaves plain decode at exactly the position, and with exactly the token, that the never-accept run does. Accepted drafts add differences only later (median 141 to 181 tokens).
2. **The attention kernel alone is not the cause.** Routing plain decode through the verify kernel changes its output (ns_ext vs ns 0/32), but spec is no closer to ns_ext than to ns (0/32, median 37 to 39).
3. So the kept row's numerics depend on the row count of the whole verify graph: the linear layers, norms and attention all see k+1 rows. H2's claim that MPK's linears are row-invariant does not hold for this build.

For H3, this means a shared attention path is not enough. Parity needs every kernel in the graph to give a row the same bits whatever the row count, which is the batch-invariant kernel problem. Its cost was not measured here: M2 was not built. ns_ext's 8% is the cost of the attention change alone.

The kernel-level check E2 (verify kernel vs decode kernel, standalone) is closed without a result. The standalone extend wrapper at 3b0132d returns values off by up to 1e38, or NaN, in upstream's own test as in ours, with zero memcheck errors. The H3 ablations answer the question E2 was meant to answer.

The KV-tile mechanism behind H2 shows directly on ed771bd after the fix, where both Amperes are deterministic. Changing only the attention tiling changes the output: split KV vs plain decode is 3/64 exact on the A40 and on the A100, and the 32_64 tile (ns_T16, A100 only) is 2/64. All of these divergences are near-ties (median margin 0.13 to 0.14).

**Batch invariance (ed771bd, after the fix).** In a batch of four identical requests, row 0 equals single-request decode bit for bit (16/16 on both GPUs). Rows 1 to 3 match it on only 7 or 8 of 16 prompts, always on near-ties (maximum margin 0.3). A row's first divergence from row 0 falls on the same token on the A40 and the A100 in 14 to 15 of 16 prompts. So the batch position changes a row's arithmetic deterministically: MPK on Ampere is run-to-run deterministic but not batch invariant.

Stock HF on the A40 behaves the same way. No verify row is bit-identical to its decode row, even in fp32. bf16 flips the argmax in 0.7 to 1.4% of rows, and fp32 in none.

## 5. Length, precision and GPU (H4 and E2b)

1. **Length.** In every comparison above, outputs agree for a median of 31 to 88 tokens and almost never survive 512 tokens. That is a property of greedy decoding: one near-tie flip changes everything after it. The protocol's survival curves are in the summaries but add little beyond the first-divergence position.
2. **Precision.** Only the stock HF comparison varies accumulation precision (bf16 vs fp32 above), and there fp32 removes argmax flips. The emulator result from the plan (bf16 worst) stands. The megakernel sweep (E5) was not run, so H4 is not tested on megakernels.
3. **Cross-GPU.** 3b0132d plain decode, A40 vs A100: Qwen3-0.6B 18/64 identical, Qwen3-1.7B 3/64, H100 vs A100 0/32. ed771bd after the fix, A40 vs A100: 12/64, median first divergence 225. All divergences are near-ties. SM count and per-GPU tiling change the rounding, as expected. Before the fix, ed771bd A40 vs A100 was 0/64 with a median margin of 5.96: 43 of its 43 large-margin divergences fell in an overwrite band.

## 6. Bugs found in MPK

Reported upstream as [#851](https://github.com/mirage-project/mirage/issues/851), with one fix PR each.

| # | Bug | Effect | Issue / PR |
|---|---|---|---|
| 1 | Ampere CUTLASS linear epilogue masks only the first vector of a partial N tile, so each lm_head task writes 32 to 64 garbage logits past its slice | A100 run-to-run nondeterminism; large-margin errors on the A40; at B > 1 rows 1 to 3 lose `,` and `.` | [#848](https://github.com/mirage-project/mirage/issues/848) / [#852](https://github.com/mirage-project/mirage/pull/852) |
| 2 | Ampere paged attention reads a stale parameter layout, so the page stride is the float bits of 1e-6 | Illegal memory access at B > 1 | existing [#795](https://github.com/mirage-project/mirage/issues/795) / [#853](https://github.com/mirage-project/mirage/pull/853) |
| 3 | `wg_sync` compiles to `brkpt` below Hopper | Ampere split-KV traps | [#849](https://github.com/mirage-project/mirage/issues/849) / [#854](https://github.com/mirage-project/mirage/pull/854) |
| 4 | Ampere split-KV stores a per-warp partial log-sum-exp | Split-KV output degrades past 256 tokens | [#850](https://github.com/mirage-project/mirage/issues/850) / [#855](https://github.com/mirage-project/mirage/pull/855) |

Also found, but not filed by us:

1. On Hopper, ed771bd's attention codegen has a missing format marker, and its split-KV call puts the page stride in the ROTARY_DIM slot. Upstream PR #828 fixes both. We patched them locally to run the H100 arms.
2. Prompt-lookup spec decode is not connected to the MODE_OFFLINE runtime, on any backend.
3. mirage's own test-mode tests fail at ed771bd after the unified KV cache pool change (#747).
4. At 3b0132d, single_batch_extend's shared memory overflows the A40's budget without a check.

## 7. Pending

1. **E1 extension on the A100 (full runs 58002165 for Qwen3-1.7B and 58002166 for Qwen3-0.6B, queued behind a reservation):** the H3 ablations on Ampere with 64 prompts and both models, and the k = 1 and k = 7 arms with their never-accept variants. spec_k1_nacc tests whether a single extra row already changes the kept row. The smoke passed every arm on Qwen3-1.7B. On Qwen3-0.6B, k = 7 returns token ids outside the vocabulary, a limit of the 3b0132d build, so that model runs without k = 7.
2. T9 margins on those runs, then the final numbers in section 4.

## 8. Caveats

1. ed771bd's demo decodes to max_seq_length (2048) whatever the token limit, so its exact-match columns cover about 1200 to 2000 tokens. Survival at 512 covers the protocol's length.
2. 11 smoke records were once reused as full-run records. They were rerun and the summaries regenerated. Only one headline number moved: 3b0132d 1.7B cross-GPU went from 4/64 to 3/64.
3. The Hazy torch arm and every ed771bd number from test mode (T5 at ed771bd) are invalid and not reported.
4. One model family per system (Qwen3 on MPK, Llama-3.2-1B on Hazy), one prompt set and greedy decoding only.
5. Modal spend is about $16 of the $25 cap.
