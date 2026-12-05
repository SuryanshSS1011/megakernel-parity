# Abstract

**Bitwise parity in LLM megakernels: where determinism and verify/decode agreement break, and what restoring them costs**

Megakernels fuse a whole LLM forward pass into one persistent GPU kernel, scheduling tasks across SMs with fine-grained, on-device synchronization. That speed comes at the cost of numerical guarantees that layer-by-layer inference gives almost for free. The two that matter the most are run-to-run determinism, and the parity between speculative decoding's verify step and plain decoding that greedy speculative decoding assumes.

We study both in three open megakernel systems: the Hazy low-latency Llama megakernel, Mirage's MPK and Cohere's decode megakernel. We ran Llama-3.2-1B, Qwen3-0.6B, 1.7B and 8B, and the 30B mixture-of-experts North Mini Code on A40, A100 and H100 GPUs. Every divergence is classified by the fp32 top-2 logit margin at the first differing token, which separates rounding near-ties from faults.

**Hazy is not deterministic.** Twenty launches give twenty distinct logit streams on every prompt. Two causes combine: the down-projection rounds its bf16 accumulations in arrival order, and cross-SM handoffs lack release/acquire ordering. Neither fix alone helps. A fixed-order fp32 combine plus memory fences gives bit-identical outputs at 9% latency cost.

**MPK is bitwise deterministic on Ampere and at the older 3b0132d build** once seven correctness bugs are separated out. Several of these looked like numerical divergence until the margins exposed them, and six are now reported upstream, five with fixes. Yet MPK's speculative decoding agrees with plain decoding on only 0 to 3% of 512-token generations, all on near-ties. A row-invariance harness shows the linear tasks give a row the same bits at any batch size. The dependence is in the verify attention, plus an argmax that breaks exact ties by lane rather than by token id, over vocabulary chunks whose size changes with the number of draft tokens. Running verify attention as sequential decode attention and sending argmax ties to the lowest token id restores exact token parity at k = 1, 3 and 5 on 64/64 prompts. This costs 5 to 7% at k = 1 and 33 to 45% at k = 3.

**Cohere's megakernel repeats Hazy's mistake in a new place.** It has the memory fences Hazy lacks, but its O-proj and MoE router add four bf16 partial sums in arrival order, so every relaunch gives a different logit stream and near-ties in the router can switch experts. Reading the code predicted this before any run. Setting those two GEMMs to a single split makes decode bitwise deterministic over 32 prompts at 12.5% cost, and makes the rows of a batch identical to each other. Its torch prefill path, which a speculative verifier would use, picks the megakernel's token at 98.7% of positions and routes at least one MoE layer differently at about 90% of them, almost always on a router near-tie. The single-split fix leaves both numbers unchanged.

**Determinism and fidelity are independent.** Summation order decides determinism; accumulation precision decides fidelity. An fp32 combine cuts disagreement with an fp32 reference from 1.26% to about 0.75% of tokens, regardless of order. The Cohere results show the same split: determinism came from fixing the order, and parity with the verify path did not follow. Megakernels can be made bitwise reproducible and verify-consistent, but only by auditing every reduction order, tie rule and memory-ordering edge, not by fixing attention alone.

## Key numbers

| Question | Result |
|---|---|
| Hazy run-to-run (H100) | 20/20 distinct logit streams per prompt; fixed-order fp32 combine + fences: 32/32 identical, +9% latency |
| MPK run-to-run (A40, A100, H100) | bitwise deterministic after the lm_head fix (Ampere); H100 at ed771bd nondeterministic on near-ties, cause unidentified |
| MPK spec vs plain decode (3b0132d) | 0 to 3% exact; never-accept twin leaves at the same token in 80 to 92% of prompts |
| Linear tasks, 1 to 7 rows | row 0 bit-identical (8 rows: bug) |
| Row-invariant verify + lowest-index argmax ties | 64/64 identical at k = 1, 3, 5, both models; cost 5 to 7% (k = 1), 33 to 45% (k = 3) |
| Cohere run-to-run (H100, North Mini Code) | stock: 0/128 relaunches with identical logits; split-K 1 for O-proj and router: 128/128, +12.5% |
| Cohere batch of 8 | stock rows agree on 7/32 prompts; split-K 1: 32/32, and each row matches batch 1 on 30/32 |
| Cohere prefill path vs decode | 98.7% same token; about 90% of positions route an MoE layer differently, router gap about 0.02 |
| Cohere speculative decoding verified inside the megakernel (batch-independent tiling) | token- and logit-identical to plain decoding on 32/32 prompts at k = 1, 3, 7; no kernel change |
| Disagreement with an fp32 model | Hazy bf16 1.26%, fp32 combine 0.71 to 0.78%, MPK 0.78 to 0.81%, stock HF bf16 1.00 to 1.12% |
| Bugs | 4 MPK Ampere bugs filed with fixes (#848 to #855 incl. #795); the argmax tie rule filed with a fix (#858, #861) and a decode k-norm/RoPE bug (#859); 2 more at 3b0132d; Hazy arrival-order combine filed (Hazy #18) |
