# Run log

One entry per task, newest last. Each entry records the date, task id, Slurm job ids, GPU and node, wall time, each acceptance check with pass or fail, the headline numbers and any fix the run needed. Fixes to code are committed separately, and each one is named here with its commit.

## Template

```text
### YYYY-MM-DD, T<n> <job name>
Jobs: <ids>. GPU: <A40 | A100-...>, node <host>. Wall time: <h:mm>.
Acceptance: <check>: pass | fail. <check>: pass | fail.
Numbers: <exact-match rates with 95% intervals, failures, compile times>.
Fixes: <commit and reason, or none>.
Next: <task>.
```

### 2026-11-27, T1 probe
Jobs: 57733341. GPU: A40, node p-ic-4005. Wall time: 0:00 (17 s), after about 1.5 days in the queue.
Acceptance: HF_TOKEN set in .env: pass. ROAR_ACCOUNT=szs339_cr_default and ROAR_PARTITION=standard, chosen by the user from `open` and `szs339_cr_default`: pass. Probe exit 0: pass.
Numbers: driver 580.178.04, CUDA 13.0, A40 46068 MiB, compute capability 8.6. CUDA modules 11.5.0, 12.6.0, 12.6.2, 12.6.3, 12.9.1 and 13.0.0. Python modules 3.6.8, 3.11.2 and 3.12.12. Compute nodes reach PyPI (200) and Hugging Face (200). Partition `standard` has a 14-day limit, so T7 needs no --time override. Chose MKP_CUDA_MODULE=cuda/12.9.1, the newest 12.x not above CUDA 13.0, which setup pairs with torch 2.7.1 cu128, and MKP_PYTHON_MODULE=python/3.11.2.
Storage: quota_check on 2026-11-29 shows home at 16.2 GB (101%), work at 92.2 GB (72%) and scratch at 252.7 GB. On the user's instruction nothing uses home. .env redirects XDG_CACHE_HOME, Triton, torch extensions, inductor, CUDA_CACHE_PATH and matplotlib to /scratch/sss6371/cache, and XDG config, XDG data and PYTHONUSERBASE to /storage/work/sss6371.
Fixes: none to code.
Next: T2 setup on the login node.

### 2026-11-29, fix: CUDA module selection
ROAR loads cuda/12.6.2 by default, and slurm/common.sh loaded MKP_CUDA_MODULE only when no nvcc was on PATH, so the cuda/12.9.1 chosen in T1 was ignored. The first T2 attempt on submit04 started installing torch 2.7.1 cu126 and was stopped during that install. Its partial venv at /storage/work/sss6371/envs/mkparity was deleted before rerunning. common.sh now loads MKP_CUDA_MODULE whenever it is set, and Lmod swaps it in for the default. With the fix, nvcc reports release 12.9 and CUDA_HOME is /storage/icds/RISE/sw8/cuda/cuda-12.9.1. The setup log from the stopped attempt is kept as slurm/logs/setup-login-attempt1.out.

### 2026-11-29, T2 setup
Jobs: none, login node submit04. GPU: none. Wall time: 0:20 for the second attempt, from 15:59 to 16:19.
Acceptance: data/prompts/eval64.jsonl has 64 lines: pass. Model step prints ok for Qwen/Qwen3-1.7B, Qwen/Qwen3-0.6B and meta-llama/Llama-3.2-1B-Instruct, so the token has gated-repo read access: pass.
Numbers: torch 2.7.1+cu128 built against cuda/12.9.1 and python/3.11.2. CPU pytest suite: 53 passed. Storage after setup: work 100.4 GB (78%) and home unchanged at 16.2 GB, so nothing was written to home.
Fixes: 2627ba4 makes MKP_CUDA_MODULE load even when the site's default cuda/12.6.2 is already loaded. See the fix entry above.
Next: T3 build, with T4 smoke queued behind it and T6 HF baselines submitted alongside, since T6 only needs T2.

### 2026-11-29, fix: env_report JSON
mirage's get_configurations_from_gpu prints `sm_cnt:  N` to stdout, and build.sbatch redirects env_report's stdout into results/env/<gpu>.json, so the first line of results/env/A40.json is that print and the file is not valid JSON. Nothing in the repository reads these files. env_report now sends stdout to stderr around the mirage call, and tests/test_env_report.py checks it, failing before the fix and passing after it. The existing results/env/A40.json is kept unchanged, because results are never overwritten. A JSON reader would need to skip its first line.

### 2026-11-29, T3 build
Jobs: 57827100. GPU: A40, node p-ic-4012. Wall time: 0:04 (4 min 29 s), started 16:32 after about 10 minutes in the queue.
Acceptance: log ends with `build ok`: pass. Worker and scheduler counts printed: pass. results/env/A40.json exists: pass, though its first line is a stray mirage print (see the fix entry above).
Numbers: sm_cnt 84, num_workers 64, num_schedulers 80. mirage ed771bd, torch 2.7.1+cu128, nvcc 12.9, driver 580.178.04.
Fixes: env_report stdout fix, committed separately. It does not affect the build.
Next: T4 smoke (job 57827101, running on p-ic-4012). T6 HF baselines (job 57827102) is running on p-ic-4011.

### 2026-11-29, T6 hf_baselines
Jobs: 57827102. GPU: A40, node p-ic-4011. Wall time: 0:09 (9 min 23 s), started 16:32.
Acceptance: all six results/hf_parity/A40/*.jsonl exist with 128 lines each: pass. Log ends without a traceback: pass.
Numbers: verify(k+1) against decode(1) on stock Hugging Face kernels, 128 windows and 576 rows per setting, with 95% Wilson intervals.

| Model | Setting | Bitwise rows | Argmax flips |
|---|---|---|---|
| Llama-3.2-1B-Instruct | bf16 SDPA | 0/576 [0, 0.66%] | 4/576 = 0.69% [0.27, 1.77] |
| Llama-3.2-1B-Instruct | bf16 eager | 0/576 [0, 0.66%] | 6/576 = 1.04% [0.48, 2.25] |
| Llama-3.2-1B-Instruct | fp32 SDPA | 0/576 [0, 0.66%] | 0/576 [0, 0.66%] |
| Qwen3-1.7B | bf16 SDPA | 0/576 [0, 0.66%] | 8/576 = 1.39% [0.71, 2.72] |
| Qwen3-1.7B | bf16 eager | 0/576 [0, 0.66%] | 6/576 = 1.04% [0.48, 2.25] |
| Qwen3-1.7B | fp32 SDPA | 0/576 [0, 0.66%] | 0/576 [0, 0.66%] |

No verify row was bit-identical to its decode row in any setting, fp32 included, so stock HF verify is not bitwise-faithful on the A40. In fp32 the differences never flipped the argmax, while bf16 flipped 0.7% to 1.4% of rows.
Fixes: none.
Next: T4 smoke is still running.
