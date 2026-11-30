# Parity summary

14 run files loaded.

| Comparison | Exact outputs | Median first divergence | Survival at 128 / 512 |
|---|---|---|---|
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: ns_nocache vs ns | 1/1 (100.0%, CI 21 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-0.6B: torch vs ns | 0/1 (0.0%, CI 0 to 79%) | 16 | n/a / n/a |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: ns_nocache vs ns | 1/1 (100.0%, CI 21 to 100%) | none | 100% / 100% |
| mpk NVIDIA A40 Qwen/Qwen3-1.7B: torch vs ns | 0/1 (0.0%, CI 0 to 79%) | 14 | n/a / n/a |

## Failed launches

1. mpk ns_B4: 2
1. mpk ns_T16: 2
1. mpk ns_splitkv: 2
1. mpk spec_k3: 2
