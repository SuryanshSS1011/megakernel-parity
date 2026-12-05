# Upstream contributions

Bugs found by this study and reported to the projects, each with the evidence and, where we had one, a fix. Status as of 2026-12-05.

## Mirage (MPK)

| | Title | Fix | Found by |
|---|---|---|---|
| [#851](https://github.com/mirage-project/mirage/issues/851) | Ampere persistent kernel: nondeterministic tokens at B=1, faults at B>1, broken split-KV (parent of the four below) | | |
| [#848](https://github.com/mirage-project/mirage/issues/848) | CUTLASS linear epilogue writes 32 to 64 garbage logits past each lm_head task | [#852](https://github.com/mirage-project/mirage/pull/852) | Large-margin divergences in the overwrite band; A100 run-to-run nondeterminism |
| [#795](https://github.com/mirage-project/mirage/issues/795) (existing) | Paged-attention registration reads a stale parameter layout, so batch > 1 crashes | [#853](https://github.com/mirage-project/mirage/pull/853) | Illegal memory access at B > 1 |
| [#849](https://github.com/mirage-project/mirage/issues/849) | `wg_sync` compiles to `brkpt` below Hopper, so Ampere split-KV traps | [#854](https://github.com/mirage-project/mirage/pull/854) | Split-KV launch failure |
| [#850](https://github.com/mirage-project/mirage/issues/850) | Ampere split-KV stores a per-warp partial log-sum-exp | [#855](https://github.com/mirage-project/mirage/pull/855) | Split-KV output degrading past 256 tokens |
| [#858](https://github.com/mirage-project/mirage/issues/858) | Argmax ties go to a lane, not the lowest token id, so the winner depends on the chunking | [#861](https://github.com/mirage-project/mirage/pull/861), with a test-mode test | The dependence on draft length left after row-invariant verify (findings section 4) |
| [#859](https://github.com/mirage-project/mirage/issues/859) | Ampere single_batch_decoding skips k-norm and RoPE on the new key while the sequence fits in one KV chunk | | Garbage output on every prompt under 64 tokens at 3b0132d |

## Hazy Megakernels

| | Title | Fix |
|---|---|---|
| [#18](https://github.com/HazyResearch/Megakernels/issues/18) | low-latency-llama: decode is not run-to-run deterministic; the down-projection's bf16 store_add rounds in arrival order | Patches linked in the issue ([experiments/hazy/patches](../experiments/hazy/patches)) |
| [#16, comment](https://github.com/HazyResearch/Megakernels/issues/16#issuecomment-7425276283) | Independent reproduction of the +9% cost of release/acquire fences, and why fences alone are not enough for bitwise determinism | |

## Not filed

1. The MPK norm_linear tail atom and eight-row path bugs: the kernel is no longer built for Ampere at current mirage (findings section 6).
2. Cohere megakernel: the nondeterminism is a known trade-off of split-K with bf16 reduction, and the fix is a tiling setting rather than a code change (findings section 7).
