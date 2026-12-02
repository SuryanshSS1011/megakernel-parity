# Parity summary

27 run files loaded.

| Comparison | Exact outputs | Median first divergence | Survival at 128 / 512 |
|---|---|---|---|
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-0.6B: ns_T16 vs ns | 0/1 (0.0%, CI 0 to 79%) | 40 | 0% / 0% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_T16 vs ns | 0/1 (0.0%, CI 0 to 79%) | 21 | 0% / 0% |
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: ns_nocache vs ns | 1/1 (100.0%, CI 21 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: torch vs ns | 0/1 (0.0%, CI 0 to 79%) | 16 | n/a / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_nocache vs ns | 1/1 (100.0%, CI 21 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: torch vs ns | 0/1 (0.0%, CI 0 to 79%) | 14 | n/a / n/a |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_T16 vs ns | 0/1 (0.0%, CI 0 to 79%) | 220 | 100% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_splitkv vs ns | 0/1 (0.0%, CI 0 to 79%) | 186 | 100% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 0 vs ns | 0/1 (0.0%, CI 0 to 79%) | 39 | 0% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 1 vs ns | 0/1 (0.0%, CI 0 to 79%) | 186 | 100% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 1 vs row 0 | 0/1 (0.0%, CI 0 to 79%) | 39 | 0% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 2 vs ns | 0/1 (0.0%, CI 0 to 79%) | 230 | 100% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 2 vs row 0 | 0/1 (0.0%, CI 0 to 79%) | 39 | 0% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 3 vs ns | 0/1 (0.0%, CI 0 to 79%) | 186 | 100% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 3 vs row 0 | 0/1 (0.0%, CI 0 to 79%) | 39 | 0% / 0% |
| mpk Qwen/Qwen3-0.6B: ns on NVIDIA A40 vs NVIDIA A100-PCIE-40GB | 0/1 (0.0%, CI 0 to 79%) | 10 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA A40 vs NVIDIA A100-PCIE-40GB | 0/1 (0.0%, CI 0 to 79%) | 15 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H100 80GB HBM3 vs NVIDIA A100-PCIE-40GB | 0/1 (0.0%, CI 0 to 79%) | 14 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H200 vs NVIDIA A100-PCIE-40GB | 0/1 (0.0%, CI 0 to 79%) | 14 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H100 80GB HBM3 vs NVIDIA A40 | 0/1 (0.0%, CI 0 to 79%) | 14 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H200 vs NVIDIA A40 | 0/1 (0.0%, CI 0 to 79%) | 14 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H200 vs NVIDIA H100 80GB HBM3 | 0/1 (0.0%, CI 0 to 79%) | 220 | 100% / 0% |

## Failed launches

1. mpk ns_B4: 4
1. mpk ns_T16: 2
1. mpk ns_splitkv: 4
1. mpk spec_k3: 2
