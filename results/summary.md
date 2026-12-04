# Parity summary

428 run files loaded.

| Comparison | Exact outputs | Median first divergence | Survival at 128 / 512 |
|---|---|---|---|
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 2/8 (25.0%, CI 7 to 59%) | 238.5 | 75% / 25% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 0/8 (0.0%, CI 0 to 32%) | 137.5 | 50% / 0% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 113 | 50% / 25% |
| mpk NVIDIA A100-PCIE-40GB Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 155 | 62% / 38% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_nocache vs ns | 4/4 (100.0%, CI 51 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: torch vs ns | 0/64 (0.0%, CI 0 to 6%) | 69.5 | 20% / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 8/8 (100.0%, CI 68 to 100%) | none | 100% / 100% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_T16 vs ns | 10/32 (31.2%, CI 18 to 49%) | 435.5 | 97% / 59% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_splitkv vs ns | 2/32 (6.2%, CI 2 to 20%) | 218.0 | 69% / 12% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_rep r1 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 240 | 100% / 38% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_rep r2 vs r0 | 2/8 (25.0%, CI 7 to 59%) | 347.0 | 100% / 38% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_rep r3 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 301 | 100% / 38% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_rep r4 vs r0 | 1/8 (12.5%, CI 2 to 47%) | 485 | 100% / 50% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 0 vs ns | 1/16 (6.2%, CI 1 to 28%) | 214 | 81% / 6% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 1 vs ns | 0/16 (0.0%, CI 0 to 19%) | 255.0 | 88% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 1 vs row 0 | 1/16 (6.2%, CI 1 to 28%) | 306 | 81% / 12% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 2 vs ns | 0/16 (0.0%, CI 0 to 19%) | 265.0 | 94% / 0% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 2 vs row 0 | 0/16 (0.0%, CI 0 to 19%) | 203.5 | 75% / 6% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 3 vs ns | 1/16 (6.2%, CI 1 to 28%) | 197 | 81% / 12% |
| mpk NVIDIA H100 80GB HBM3 Qwen/Qwen3-1.7B: ns_B4 row 3 vs row 0 | 1/16 (6.2%, CI 1 to 28%) | 193 | 75% / 12% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA A40 vs NVIDIA A100-PCIE-40GB | 0/64 (0.0%, CI 0 to 6%) | 43.5 | 12% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H100 80GB HBM3 vs NVIDIA A100-PCIE-40GB | 0/32 (0.0%, CI 0 to 11%) | 39.5 | 0% / 0% |
| mpk Qwen/Qwen3-1.7B: ns on NVIDIA H100 80GB HBM3 vs NVIDIA A40 | 0/32 (0.0%, CI 0 to 11%) | 61.0 | 19% / 0% |
