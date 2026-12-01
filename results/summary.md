# Parity summary

287 run files loaded.

| Comparison | Exact outputs | Median first divergence | Survival at 128 / 512 |
|---|---|---|---|
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 2/8 (25.0%, CI 7 to 59%) | 238.5 | 75% / 25% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 0/8 (0.0%, CI 0 to 32%) | 137.5 | 50% / 0% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 113 | 50% / 25% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 155 | 62% / 38% |
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: ns_nocache vs ns | 1/1 (100.0%, CI 21 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: torch vs ns | 0/1 (0.0%, CI 0 to 79%) | 16 | n/a / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_nocache vs ns | 4/4 (100.0%, CI 51 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: torch vs ns | 0/64 (0.0%, CI 0 to 6%) | 69.5 | n/a / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA A40 vs NVIDIA A100-PCIE-40GB | 0/64 (0.0%, CI 0 to 6%) | 43.5 | 12% / 0% |

## Failed launches

1. mpk ns_B4: 2
1. mpk ns_T16: 2
1. mpk ns_splitkv: 2
1. mpk spec_k3: 2
