# Parity summary

884 run files loaded.

| Comparison | Exact outputs | Median first divergence | Survival at 128 / 512 |
|---|---|---|---|
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_T16 vs ns | 2/64 (3.1%, CI 1 to 11%) | 103.0 | 42% / 3% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_splitkv vs ns | 3/64 (4.7%, CI 2 to 13%) | 239 | 81% / 12% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 0 vs ns | 16/16 (100.0%, CI 81 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 1 vs ns | 7/16 (43.8%, CI 23 to 67%) | 125 | 69% / 44% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 1 vs row 0 | 7/16 (43.8%, CI 23 to 67%) | 125 | 69% / 44% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 2 vs ns | 7/16 (43.8%, CI 23 to 67%) | 222 | 88% / 44% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 2 vs row 0 | 7/16 (43.8%, CI 23 to 67%) | 222 | 88% / 44% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 3 vs ns | 8/16 (50.0%, CI 28 to 72%) | 152.0 | 81% / 50% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_B4 row 3 vs row 0 | 8/16 (50.0%, CI 28 to 72%) | 152.0 | 81% / 50% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-8B: ns_rep r1 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-8B: ns_rep r2 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-8B: ns_rep r3 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-8B: ns_rep r4 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B2 vs ns | 16/16 (100.0%, CI 81 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B8 vs ns | 16/16 (100.0%, CI 81 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_nocache vs ns | 4/4 (100.0%, CI 51 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_splitkv vs ns | 3/64 (4.7%, CI 2 to 13%) | 290 | 81% / 9% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: torch vs ns | 0/64 (0.0%, CI 0 to 6%) | 79.0 | 25% / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 0 vs ns | 16/16 (100.0%, CI 81 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 1 vs ns | 7/16 (43.8%, CI 23 to 67%) | 125 | 69% / 44% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 1 vs row 0 | 7/16 (43.8%, CI 23 to 67%) | 125 | 69% / 44% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 2 vs ns | 8/16 (50.0%, CI 28 to 72%) | 224.5 | 88% / 50% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 2 vs row 0 | 8/16 (50.0%, CI 28 to 72%) | 224.5 | 88% / 50% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 3 vs ns | 8/16 (50.0%, CI 28 to 72%) | 152.0 | 81% / 50% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_B4 row 3 vs row 0 | 8/16 (50.0%, CI 28 to 72%) | 152.0 | 81% / 50% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA A40 vs NVIDIA A100-PCIE-40GB | 12/64 (18.8%, CI 11 to 30%) | 225.0 | 80% / 28% |

## Failed launches

1. mpk ns: 64
1. mpk ns_B4: 16
1. mpk ns_rep: 40
1. mpk ns_splitkv: 64
