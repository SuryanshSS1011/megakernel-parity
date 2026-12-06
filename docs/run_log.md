# Run log

This is the project's lab notebook, kept exactly as it was written during the runs. It uses the working shorthand of the time; [findings.md](findings.md) is the readable account, and [timeline.md](timeline.md) the overview. The runbook, Slurm jobs, agent rules and planning documents it mentions, and the commit hashes it cites, are on the [`lab-notebook`](../../../tree/lab-notebook) branch, which keeps every commit as it was made; `main` holds the same work regrouped by topic.

| Shorthand | Meaning |
|---|---|
| H1 / H2 / H3 / H4 | hypotheses: Hazy order nondeterminism and its fix; MPK speculative vs plain decoding gap; one attention path restores parity; precision and length |
| RQ1 / RQ2 / RQ3 | research questions: determinism; verify vs decode; mitigation cost |
| E1 | speculative vs plain decoding on the same build |
| E2 / E2b | standalone verify-kernel check; cross-GPU comparison |
| E3 | Hazy run-to-run repeats |
| E5 | fp32 agreement (per-token disagreement with an fp32 model) |
| T1 to T10 | the ten GPU tasks of the runbook (T5 kernel checks, T6 Hugging Face baselines, T9 margin classification, T10 Hazy on Modal) |
| M1, m1 / rf / m1rf / fa / farf | Hazy: fixed-order fp32 combine; release/acquire fences; both; fp32 arrival-order combine; with fences |
| M2, m2 / m2am / am | MPK: row-invariant verify; with lowest-index argmax ties; the tie rule alone |
| ns, spec_k*, nacc, nt | plain decoding; speculative decoding; never-accept control; norm_linear with no tail atom |
| split1 | Cohere: split-K 1 for O-proj and router |
| bug 1 to bug 7 | lm_head epilogue overrun; stale paged-attention layout; wg_sync trap; split-KV log-sum-exp race; short-sequence key transform skip; norm_linear tail atom; norm_linear eight-row path |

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

### 2026-11-29, T4 smoke
Jobs: 57827101. GPU: A40, node p-ic-4012. Wall time: 0:11 (11 min 25 s), started 16:37. Slurm state FAILED, exit 1.
Acceptance: all 14 launches return 0: fail, 6 of 14 pass. results/summary_smoke_A40.md lists every arm: pass, with the four broken arms under "Failed launches". Go/no-go gate (every MPK arm fails): not triggered, because ns and ns_nocache run on sm_86.

| Arm | Qwen3-1.7B | Qwen3-0.6B | Failure |
|---|---|---|---|
| ns | rc 0, 106 s | rc 0, 75 s | |
| ns_nocache | rc 0, 81 s | rc 0, 73 s | |
| torch | rc 0, 31 s | rc 0, 19 s | |
| spec_k3 | rc 1, 27 s | rc 1, 20 s | nvcc: namespace "kernel" has no member find_ngram_partial_kernel, find_ngram_global_kernel, target_verify_greedy_kernel, single_batch_extend_kernel |
| ns_T16 | rc 1, 38 s | rc 1, 32 s | nvcc: static_assert(S_TOTAL_OFFSET <= MAX_DYNAMIC_SHARED_MEMORY_SIZE) in tasks/ampere/multitoken_paged_attention_32_64.cuh:208 |
| ns_splitkv | rc 1, 21 s | rc 1, 11 s | paged_attention_split_kv_layer raises ValueError: Unsupported target CC: 86 |
| ns_B4 | rc 1, 67 s | rc 1, 64 s | runtime: CUDA error, illegal memory access |

Numbers: ns_nocache matches ns exactly on both models, 1/1 (95% CI 21 to 100%), so kernel reuse does not change the output. The torch arm diverges from MPK ns at token 14 on Qwen3-1.7B and token 16 on Qwen3-0.6B. Every failure is identical on both models, so none is flaky.
Finding on spec_k3: at mirage ed771bd the prompt-lookup kernels exist in tasks/speculative_decoding/prompt_lookup.cuh and target_verify.cuh, and single_batch_extend.cuh exists in tasks/ampere, but tasks/ampere/task_header.cuh includes none of them, and neither does tasks/hopper/task_header.cuh. Only tasks/blackwell/task_header.cuh includes spec-decode headers, and those are the EAGLE-3 and MTP ones. MPK spec decode therefore cannot be built for sm_86 as pinned, which blocks E1 (verify vs decode) on the A40 and A100.
Estimates: kernel compile plus a 64-token launch takes 73 to 106 s per arm for ns. The smoke run has no cached-kernel launch, so the per-launch time at 512 tokens for T7 and T8 cannot be revised yet. With 4 of the 9 full-sweep arms failing at build time, T7 would fail about 44% of launches, far above its 2% acceptance limit.
Fixes: none. Making spec_k3 build needs a patch to mirage's headers, and dropping arms changes the experiment definition. Both are outside the RUNBOOK, so T5, T7 and T8 are not submitted until the user decides (CLAUDE.md stop condition 6).
Next: waiting on the user.

### 2026-11-29, patch: Ampere spec-decode includes
The user approved patching mirage so spec_k3 can build on Ampere, and approved running T5 meanwhile. experiments/mpk/patches/ampere_spec_decode.patch adds three includes to tasks/ampere/task_header.cuh at ed771bd: single_batch_extend.cuh, speculative_decoding/prompt_lookup.cuh and speculative_decoding/target_verify.cuh. All three are plain CUDA or sm80 code with `#pragma once`, and no other header includes them. The patch adds no arithmetic and changes no other kernel. Headers are only instantiated when a task uses them, so ns, ns_nocache and torch compile to the same code as before. slurm/setup.sh (mirage step) now applies every experiments/mpk/patches/*.patch after checkout and skips any already applied. It was applied on submit04, and the log is slurm/logs/setup-mirage-patch.out. The mirage commit stays ed771bd, with task_header.cuh modified. ns_T16, ns_splitkv and ns_B4 are not patched. Their failures are recorded as Ampere limits.

### 2026-11-29, T5 kernels, first run
Jobs: 57827973. GPU: A40, node p-ic-4006. Wall time: 0:00 (32 s), from 17:09:36 to 17:10:08. It finished before the mirage patch first touched a header at 17:10:37, so it compiled against unmodified ed771bd.
Acceptance: results/mpk_kernels/A40.json exists: pass, but every check errored.
Numbers: none. linear and lm_head failed in the harness with "KV page pool too small: 8 request(s) need 8 pages at once but max_num_pages is 1". attention failed to compile at 16 tokens, with static_assert(S_TOTAL_OFFSET <= MAX_DYNAMIC_SHARED_MEMORY_SIZE) and static_assert(PAGE_SIZE % KV_TILE_SIZE == 0) in tasks/ampere/multitoken_paged_attention_32_64.cuh.
Finding: Ampere picks the attention variant from MAX_TOKENS times query heads per KV group, which is 2 for Qwen3. 8 tokens gives 16 and the 4_16 variant (64-token KV tiles), which builds. 16 tokens gives 32 and the 32_64 variant (128-token KV tiles), which needs more than the roughly 99 KB of dynamic shared memory MPK allows on sm_86 and does not divide 64-token pages. This is also why ns_T16 fails in T4. sm_80 allows 160 KB, so the A100 may get past the first assert but not the page-size one.
Next: harness fix, then a rerun to results/mpk_kernels/A40-r2.json, so this file is kept as it is.

### 2026-11-29, fix: kernel_parity harness
make_pk now sets max_num_pages to at least the request count, because MPK rejects a smaller pool even for checks that never touch the KV cache. check_attention now builds each prefill size separately and records a size that fails to build as prefill_<n>_error. It compares rows against prefill(16) when that builds, and otherwise against the largest size that did, with keys named prefill_<n>_vs_<ref>. The token counts and shapes are unchanged. tests/test_kernel_parity.py covers both changes, failing before the fix and passing after it. CPU suite: 56 passed.

### 2026-11-29, patch: Ampere spec-decode includes, second version
The first smoke retry (job 57828074, node p-ic-4006, 2 min 52 s) got spec_k3 past the missing kernels but stopped at "single_batch_extend.cuh: fatal error: common.h: No such file or directory". single_batch_extend.cuh, prompt_lookup.cuh and target_verify.cuh still use the include names from before mirage's tasks/common/ refactor (#523, 2025-10-12), which renamed tasks/common.h to tasks/common/worker_config.h. That version of the patch would also have broken every arm, because it puts the include in the shared Ampere task header. The patch now also points those three files at tasks/common/common_header.cuh and tasks/common/worker_config.h. A header compile on the login node (nvcc 12.9, sm_86, the runner's defines, -rdc=true) exits 0 both with and without the patch. Setup log: slurm/logs/setup-mirage-patch2.out. The same retry gave unchanged failures for ns_T16, ns_splitkv and ns_B4 (illegal memory access).

### 2026-11-29, T5 kernels, second run, and fix: one process per check
Jobs: 57833857. GPU: A40, node p-ic-4011. Wall time: 0:00 (29 s), started 20:22. Slurm state FAILED, exit 1. No results file was written, so results/mpk_kernels/A40-r2.json does not exist.
With the page pool fixed, linear reached MPK and failed with "CUDA error: an illegal memory access was encountered". This is the same error class as ns_B4 in T4. Both run more than one request (linear starts at M = 8 rows with 8 requests). A CUDA fault poisons the process's CUDA context, so the next check died at torch.Generator(device="cuda") before any result was saved, and lm_head and attention never ran. The fault itself is recorded as a finding and not debugged further.
Fix: when kernel_parity.py runs more than one check, it now runs each check in its own Python process and merges the reports. A crashed check is recorded as "check process exited <rc>: <last line>". Checks, shapes and seeds are unchanged. tests/test_kernel_parity.py adds two tests for this, failing before the fix and passing after it. CPU suite: 58 passed.
Next: a third T5 run to results/mpk_kernels/A40-r3.json.

### 2026-11-29, T5 kernels, third run (stopped)
Jobs: 57833893. GPU: A40, node p-ic-4011. Wall time: 0:01 (1 min 14 s), started 20:27. Slurm state COMPLETED, exit 0.
Acceptance: results/mpk_kernels/A40-r3.json exists: pass, but every check errored again, so it holds no parity numbers. With the per-check processes, all three checks ran and the report was written.
Numbers: none. linear and lm_head: "CUDA error: an illegal memory access was encountered", as in the second run. attention: all five prefill sizes (1, 2, 4, 8 and 16) failed to compile with the same two static asserts in tasks/ampere/multitoken_paged_attention_32_64.cuh as the first run.
Stopped under CLAUDE.md stop condition 3: the job failed twice in a row for the same reason (linear in runs 2 and 3, attention in runs 1 and 3).
Unconfirmed leads, both pointing at how the harness sets up test mode rather than at MPK:
1. The linear and lm_head builds compile with MPK_MAX_SEQ_LENGTH=1 and 8 requests, because neither check sets max_seq_length. The illegal access may come from that default and not from the multi-request path, so it is not yet the same finding as ns_B4.
2. Even at 1 token, attention selects the 32_64 variant. With MAX_TOKENS = 1 that needs MAX_TOKENS times NUM_QO_HEADS above 16, so the harness passes more query heads per task than the demo does. In the demo, 8 tokens times 2 query heads per KV group selects 4_16. The check therefore never exercises the variant that plain decode uses on the A40.
Next: waiting on the user. T4 retry 57833856 is still running.

### 2026-11-29, T4 smoke, second retry (cancelled): spec_k3 hangs
Jobs: 57833856. GPU: A40, node p-ic-4012. Wall time: 0:17, from 20:22:15 to the cancel at 20:39:21. Slurm state CANCELLED.
With the second patch, spec_k3 on Qwen3-1.7B compiled and launched: "[MPK INIT] Total tasks: 8561, Total events: 1756", smem size 98304, "Finished Launching Persistent Kernel (Async)" at 20:24:06. It then printed nothing for 901 s with the GPU at 100% and 14383 MiB used. A full 64-token ns launch takes under 2 minutes, compile included. The job was cancelled with the user's approval, so the Qwen3-0.6B launches never ran. The cancelled launch wrote no result JSON, so results/mpk/NVIDIA_A40/Qwen_Qwen3-1.7B/spec_k3/p00_mt_bench__r0.json still holds the first retry's compile error. Only the .log reflects this run.
Root cause, from reading ed771bd: prompt-lookup spec decode is not connected to the MODE_OFFLINE runtime that demo.py uses. It is broken on every backend, not only Ampere.
1. Multi-token decode in MODE_OFFLINE needs MPK_SPEC_DECODE (persistent_kernel.cuh, prepare_next_batch), but _spec_decode_enabled in python/mirage/mpk/persistent_kernel.py:243 sets it only for method "eagle3". Prompt lookup gets the 1-token-per-step runtime while its graph has spec_length + 1 rows.
2. With MPK_SPEC_DECODE, the runtime feeds MPK_TOKEN_ROOM tokens per decode step and expects max_num_batched_tokens = K + 1, per its comment. The spec arms build with 8.
3. In spec mode the embedding always reads spec_tokens, which is [tokens[step], drafts], so the graph has no prefill path. MODE_OFFLINE runs prefill through the same graph.
4. find_ngram_global_kernel writes -1 for drafts it cannot find, and the embedding then indexes token -1.
target_verify_greedy's codegen does write runtime_config.new_token_nums and tokens + step + 1, which matches the older MODE_ONLINE prepare_next_batch. The kernels look intact. What is missing is the connection to the current runtime.
Decision (user, 2026-11-29): do not port prompt lookup into ed771bd, because E1 would then measure our own port. Instead (1) compare MPK's decode attention (paged_attention) with its verify attention (single_batch_extend) at kernel level on ed771bd, which is E2 in the plan, and (2) look for an older mirage commit where prompt lookup works on Ampere, then run E1 end to end on that separately pinned build if one exists. The include patch stays, because it is still needed to build single_batch_extend for the kernel-level comparison.

### 2026-11-29, fix: kernel_parity test-mode setup, and the new verify_vs_decode check
Cause of the T5 failures, from reading ed771bd:
1. linear and lm_head: test mode builds one request's metadata, with a token buffer of [1, max_seq_length] and prompt_length = max_num_batched_tokens. The checks ran 8 rows as 8 requests with the default max_seq_length of 1, so the runtime's prefill bookkeeping wrote past a one-element token buffer. That is the illegal memory access. It is a harness bug and probably not the same fault as ns_B4.
2. attention: in tasks/ampere/multitoken_paged_attention.cuh the first branch is `if constexpr` but the second is a plain `else if`, so the 32_64 template is instantiated in every build, and its static_assert(PAGE_SIZE % 128 == 0) must hold. The check used 64-token pages, which fail at every size. demo.py uses 4096. That also explains why ns_T16 in T4, with 4096-token pages, fails only the shared-memory assert.
Fix: every check now uses one request with max_seq_length 512, page_size 4096 and 4 pages. Row counts, shapes and seeds are unchanged.
New check verify_vs_decode, which is E2 for H2 and replaces end-to-end E1 on ed771bd as decided above. It feeds identical inputs to MPK's verify attention (single_batch_extend_attention, K + 1 rows at positions s .. s + K) and to its decode attention (paged_attention, one token per step at s, s + 1, ..., each step reading the K/V that the earlier steps wrote), then compares verify row i with decode step i bit for bit. It also compares the K/V cache rows each path wrote. It uses real Qwen3 RoPE (theta 1e6), QK-norm on, K = 1, 3, 5 and 7 (the evaluation's k values), history s = 37 and 300 (inside and across the 64-row KV chunks), and random bf16 history K/V shared by both paths. An fp32 PyTorch reference, with the QKV layout from shuffle_tensors(num_groups=kv_heads) and HF rotate_half RoPE, checks that both kernels compute the intended attention, so a setup error is not mistaken for a numerical difference. CPU suite: 60 passed, with two new tests for the reference.

### 2026-11-29, T5 kernels, fourth run, and diagnostic job (T5 stopped)
Jobs: 57834568 (kernels, p-ic-4012, 1 min 18 s, COMPLETED) and 57834820 (mpk_selftest, p-ic-4012, 25 min 26 s, COMPLETED).
Fourth run, results/mpk_kernels/A40-r4.json: every check errored again. linear, lm_head and verify_vs_decode hit "CUDA error: an illegal memory access was encountered". attention no longer hits the page-size assert but still fails static_assert(S_TOTAL_OFFSET <= MAX_DYNAMIC_SHARED_MEMORY_SIZE) in multitoken_paged_attention_32_64.cuh:208, at every size from 1 to 16 tokens, even though the demo's 8-token ns build compiles that same template.
Diagnostic (slurm/jobs/mpk_selftest.sbatch), running MPK's own test-mode tests on the A40:
1. test_rmsnorm_testmode.py: passed.
2. test_grid_dim_sweep_testmode.py, upstream's linear test: all four configs fail in Python with "KV page pool too small: N request(s) need N pages at once but max_num_pages is 1". That is the same assertion the first T5 run hit, before any GPU work.
3. test_qwen3_mlp_testmode.py: the same assertion.
4. test_windowed_attention_testmode.py: "a layer with window_size 4 reads KV group 0, which declares 0".
These fail in Python before any kernel runs, so they are not specific to Ampere. At ed771bd, mirage's own test-mode tests were not updated after the unified KV cache pool change (#747), and test mode is not a reliable base for kernel checks on this commit. The earlier harness setup matched upstream's tests, so the T5 failures are this upstream regression plus whatever Ampere-specific faults lie beneath it. They are not separable with the tools available.
compute-sanitizer memcheck on the harness's linear check compiled and launched the kernel ("Total tasks: 258, Total events: 3"), then made no progress until the 25-minute timeout. Persistent kernels that spin-wait do not finish under memcheck, so the illegal access remains unlocated.
Decision: T5 on ed771bd stops here (stop condition 3; the linear fault repeated in runs 2, 3 and 4). The kernel-level verify-vs-decode comparison moves to the 3b0132d build, whose tests/runtime_python/runtime_kernel_wrapper.cu still binds single_batch_decoding, single_batch_extend, paged_attention, prompt_lookup and verify as standalone kernels, outside test mode. That keeps E2 on the same build as E1.

### 2026-11-29, E1 build at mirage 3b0132d: setup
mirage 3b0132d (2025-09-23, "Set rdc flag to false (#491)") is the last commit before #430 introduced MODE_OFFLINE. At that commit prompt lookup runs on the runtime it was written for: prepare_next_batch does step += new_token_nums[0], which target_verify_greedy writes. Torch runs the prefill, then step is set to prompt_len and a single mpk() call decodes. Non-Hopper GPUs build with -arch=native. Tasks live in one generic tasks/ directory built on the sm80 primitives.
Added:
1. slurm/setup.sh legacy: a git worktree at /storage/work/sss6371/mirage-3b0132d with its submodules (cutlass, z3, json), and its own environment at /storage/work/sss6371/envs/mkparity-3b0132d (torch 2.7.1 cu128, and the commit's requirements, which pin transformers 4.53.0 and z3-solver 4.15), plus the Rust crates. It ran on submit03 and finished; the log is slurm/logs/setup-legacy.out. The ampere_spec_decode patch is not applied to this checkout.
2. slurm/common.sh: MIRAGE_LEGACY_COMMIT, MIRAGE_LEGACY_ROOT and MKP_LEGACY_ENV.
3. slurm/jobs/build.sbatch: writes results/env/<gpu>-<MKP_BUILD_TAG>.json when MKP_BUILD_TAG is set, so the legacy build does not overwrite results/env/A40.json.
4. experiments/mpk/patch_demo.py: a second edit set, LEGACY_EDITS, chosen when the demo still passes meta tensors as a list. It adds the runner's flags (--prompt, --save-tokens, --max-new-tokens, --ignore-eos, and --max-num-batched-tokens and --max-num-batched-requests, which are accepted and ignored, with requests asserted to be 1). It passes eos_token_id = -1 under --ignore-eos. It keeps max_seq_length at the runner's fixed 2048, so every prompt runs the same compiled kernel, and saves the first max_new_tokens generated tokens. Both arms share the torch prefill and the first token, as upstream does, so arms differ only in MPK's decode or verify step. Checked against the real 3b0132d and ed771bd demos. tests/test_patch_demo_legacy.py adds two tests.
5. slurm/jobs/e1_legacy.sbatch: runs run_mpk.py on the legacy checkout and environment, with output to results/mpk_3b0132d and a per-launch timeout of 900 s, so a hang costs minutes rather than an hour.
CPU suite: 63 passed.

### 2026-11-29, E1 legacy build and first smoke
Build: job 57835705, A40 on p-ic-4012, 3 min 29 s, COMPLETED. The log ends with `build ok`. mirage imports from /storage/work/sss6371/mirage-3b0132d, with 84 SMs, 64 workers and 80 schedulers. results/env/A40-3b0132d.json records mirage 3b0132d and torch 2.7.1+cu128, and results/env/A40.json is unchanged.
Smoke: job 57835706, p-ic-4012, 1 min 10 s, FAILED. ns failed on both models with 61 nvcc errors (MPK_MAX_NUM_BATCHED_TOKENS undefined, RuntimeConfig has no prompt_length, ...), and the runner did not reach the spec arms. The legacy demo compiled against /storage/work/sss6371/mirage/include, the ed771bd headers. mirage 3b0132d takes its include root from the MIRAGE_ROOT environment variable (python/mirage/kernel.py, get_key_paths), and common.sh exports MIRAGE_ROOT as the ed771bd checkout. e1_legacy.sbatch set only MIRAGE_HOME.
Fix: e1_legacy.sbatch now exports both MIRAGE_ROOT and MIRAGE_HOME as the legacy checkout. That is a job configuration error, not a failure of the build.

### 2026-11-29, E1 legacy smoke retry, and patch: -lstdc++fs for 3b0132d
Smoke retry: job 57835789, A40, FAILED in about 1 minute. With MIRAGE_ROOT fixed, the demo now compiles against /storage/work/sss6371/mirage-3b0132d/include and gets past nvcc. Loading the compiled kernel then failed with "ImportError: test.cpython-38-x86_64-linux-gnu.so: undefined symbol: _ZNKSt10filesystem7__cxx114path11parent_pathEv". RHEL 8's system GCC is 8.x, which keeps std::filesystem in libstdc++fs. mirage added -lstdc++fs to the MPK compile flags in #637 (2026-03-09), after 3b0132d, and ed771bd passes it.
Patch: experiments/mpk/patches-3b0132d/link_stdcxxfs.patch adds only that flag to get_compile_command in python/mirage/persistent_kernel.py. It is a link fix and changes no generated code. slurm/setup.sh legacy now applies experiments/mpk/patches-3b0132d/*.patch to the legacy checkout and skips any already applied; it was applied on submit03 (slurm/logs/setup-legacy-linkfix.out). The legacy checkout is otherwise unmodified 3b0132d.

### 2026-11-29, E1 legacy smoke, second retry
Job 57835822, A40, FAILED. With the link fix, legacy plain decode compiled, launched and decoded on both models: "Finished Launch Persistent Kernel", then coherent Qwen3 output for the smoke prompt. Qwen3-1.7B reported "Prompt length 101, generate length 1946, per-token latency 7.6875 ms", running to the fixed max_seq_length of 2048 as designed. Both launches then failed while saving tokens, with FileNotFoundError on results/mpk_3b0132d/.../p00_mt_bench__r0.demo.json. e1_legacy.sbatch passed --out as a relative path, and run_mpk.py starts the demo with cwd set to the output folder. The ed771bd runs use the absolute default.
Fix: e1_legacy.sbatch passes "$MKP_REPO/results/mpk_3b0132d" to run_mpk.py and to analyze.py.

### 2026-11-29, E1 legacy smoke, third retry: legacy plain decode passes
Job 57835832, A40, COMPLETED. ns returned 0 on both models: Qwen3-1.7B in 44 s and Qwen3-0.6B in 36 s, kernel compile included. spec_k3 and spec_k5 did not run. submit.sh passes --env values through sbatch --export=ALL,KEY=VALUE, which splits on commas, so MKP_E1_ARMS=ns,spec_k3,spec_k5 reached the job as MKP_E1_ARMS=ns.
Fixes: e1_legacy.sbatch takes MKP_E1_ARMS space-separated and joins it with commas for run_mpk.py, and submit.sh now rejects any --env value containing a comma, so the split cannot pass silently again. tests/test_slurm.py checks both cases and fails without the guard. CPU suite: 64 passed.

### 2026-11-29, E1 legacy smoke, fourth retry: spec decode does not fit the A40 at 3b0132d
Job 57835885, A40 on p-ic-4012, FAILED. The two ns launches were already finished and were skipped. Both models fail the same way:
1. spec_k3 (Qwen3-1.7B 32 s, Qwen3-0.6B 26 s): the kernel compiles, then "CUDA kernel launch error: an illegal memory access was encountered" at the first persistent-kernel launch, after the torch prefill.
2. spec_k5 (14 s and 16 s): nvcc fails in tasks/norm_linear.cuh:55, 56 and 85 with "division by zero".
Cause, from the 3b0132d source: runtime_header.h gives sm_86 MAX_SHARE_MEMORY_SIZE = 96 * 1024 = 98304 bytes, while sm_80 gets 160 * 1024.
1. For Qwen3 (2 query heads per KV head, head_dim 128), single_batch_extend's shared-memory layout with EXTEND_NUM = 3 adds up to 102560 bytes, about 4 KB over the sm_86 budget. TOTAL_SHARED_MEM_SIZE is computed but never checked (nvcc warns that it is unused), so the overflow shows up as an illegal memory access at runtime.
2. norm_linear sizes its output tile as max_power_of_two_le((MAX_SHARE_MEMORY_SIZE - 16 - 16898 * BATCH_SIZE) / (4 * (128 + BATCH_SIZE))). With spec_length + 1 = 6 rows on sm_86 the numerator is negative, the tile becomes 0, and the template divides by zero. With 4 rows (spec_k3) it is 32. On sm_80 with 6 rows it is 64.
Plain decode runs 1 row, so it fits the A40. Prompt-lookup spec decode at 3b0132d therefore needs the A100, which is already the plan's second Ampere platform. The JIT compile targets the GPU it runs on, so the same build serves the A100. The A100 smoke is job 57835912.

### 2026-11-29, E1 legacy smoke on the A100: spec decode runs
Jobs: 57835912. GPU: A100-PCIE-40GB, node p-gc-3010. Wall time: 0:06 (6 min 19 s), started 22:16:58. COMPLETED.
Acceptance: all 6 launches (ns, spec_k3 and spec_k5 on both models) returned 0, so prompt-lookup spec decode runs end to end on sm_80 at 3b0132d. results/summary_e1_smoke_A100-PCIE-40GB.md lists every arm.
Numbers, one prompt (p00_mt_bench) and 64 tokens:

| Model | spec_k3 vs ns, first differing token | spec_k5 vs ns | ms per token, ns / k3 / k5 |
|---|---|---|---|
| Qwen3-1.7B | 39 | 39 | 5.34 / 6.53 / 7.53 |
| Qwen3-0.6B | 19 | 26 | 3.58 / 2.66 / 2.85 |

Checks on Qwen3-1.7B: all three outputs are fluent and identical up to "Intense abdominal pain can be due to". There ns continues "many things", while both spec arms continue "various reasons like gastritis, appendicitis". spec_k3 and spec_k5 agree past that fork and split later, after "appendicitis,". That looks like small numerical differences flipping near-ties, not a broken code path. It is one prompt, so it is a first signal for H2, not a measurement. T9's fp32 margin analysis is the test that tells a near-tie from a logic error.
Cross-GPU, legacy plain decode, A40 vs A100 (the same 64 tokens): Qwen3-1.7B is identical; Qwen3-0.6B first differs at token 26. This is an early E2b signal, one prompt each.
Compile plus a 64-token launch took 36 to 93 s per arm. Each launch also decodes to the fixed 2048-token limit before truncating, which costs about 10 s per launch at these speeds.
Next: the full-run plan, which needs the user's approval because it changes arm lists.

### 2026-11-29, full-run plan, approved by the user ("split by build")
Prompt-lookup spec decode runs only on mirage 3b0132d and only on the A100. On ed771bd only plain decode runs: spec_k3 and spec_k5 hang, and ns_T16, ns_splitkv and ns_B4 fail at compile or launch, all recorded under T4 above. The arm lists therefore change, by the user's decision:
1. E1 on 3b0132d, A100: ns, ns_rep, spec_k3 and spec_k5, Qwen3-1.7B and Qwen3-0.6B, 64 prompts at 512 tokens (slurm/jobs/e1_legacy.sbatch, profile full).
2. Legacy plain decode on the A40: ns and ns_rep, both models, as the A40 side of the cross-GPU comparison on 3b0132d.
3. T7 on ed771bd, A40: ns, ns_nocache, ns_rep and torch, Qwen3-1.7B, 172 launches. Dropped: spec_k3, spec_k5, ns_T16, ns_splitkv and ns_B4.
4. T8 on ed771bd, A100: ns and ns_rep, 104 launches, plus the kernel checks as the job defines them. Dropped: spec_k3.
T9 margins follow on the pairs that diverge.
Code change: run_mpk.py --arms now accepts colons as separators, because submit.sh rejects commas, and it rejects unknown arm names. tests/test_run_mpk_arms.py covers both. CPU suite: 66 passed.

### 2026-11-29, E2 on 3b0132d: standalone verify-vs-decode check
Submitted jobs: E1 full on the A100 (57836524), legacy plain decode on the A40 (57836525), T7 on the A40 (57836526) and T8 on the A100 (57836534).
Added experiments/mpk/kernel_parity_legacy.py and slurm/jobs/kernels_legacy.sbatch. At 3b0132d the plain-decode graph uses single_batch_decoding and the spec-decode graph uses single_batch_extend. Inside the persistent kernel both get the full RoPE table, seq_len = step + 1 and eps 1e-6 (src/kernel/task_register.cc), and each indexes the table at seq_len - 1 itself. The check calls both through MPK's own standalone bindings (tests/runtime_python/runtime_kernel_wrapper.cu), outside test mode:
1. Decode steps through seq_len = s + 1, s + 2, ..., carrying the cache it writes. As MPK's test_decoding_w_norm.py does, it writes each new token's raw K and V to row seq_len - 1 first.
2. Verify runs single_batch_extend once with valid_len = s + 1 and extend_num = K over the same positions and history.
3. It reports verify token i against decode step i, bit for bit, the K/V cache rows each path wrote, and both against the fp32 reference from kernel_parity.py, which now takes qh and kvh.
The wrappers fix 4 query heads per KV head, head_dim 128 and extend_num <= 5, so the check uses K = 1, 3 and 5 and s = 37 and 300. The extend wrapper requests 150000 bytes of shared memory, so it runs on the A100. The job builds the runtime_kernel extension into /scratch/sss6371/runtime_kernel_3b0132d once. CPU suite: 68 passed.

### 2026-11-30, full runs: E1 (3b0132d, A100), legacy cross-GPU (3b0132d, A40), T7 (ed771bd, A40), T8 (ed771bd, A100)
Jobs, all COMPLETED with exit 0, no failed launches and no timeouts:
1. 57836524, E1 on 3b0132d, A100 on p-gc-3029, 5 h 17 min, 458 launches.
2. 57836525, legacy ns and ns_rep on 3b0132d, A40 on p-ic-4012, 2 h 24 min, 206 launches.
3. 57836526, T7 on ed771bd, A40 on p-ic-4011, 1 h 34 min, 169 launches.
4. 57836534, T8 on ed771bd, A100 on p-gc-3024, 40 min, 104 launches plus the kernel checks.
Acceptance: every comparison against ns appears in results/summary.md (ed771bd) and results/summary_e1_full_A100-PCIE-40GB.md (3b0132d), and 0% of launches failed.

Headline numbers, exact-output rate with 95% Wilson intervals:
E1, verify vs decode, 3b0132d on the A100, 64 prompts:
1. Qwen3-1.7B: spec_k3 vs ns 2/64 (3.1%, CI 1 to 11%), median first divergence at token 64. spec_k5 vs ns 1/64 (1.6%, CI 0 to 8%), median 88.
2. Qwen3-0.6B: spec_k3 and spec_k5 vs ns 0/64 each (CI 0 to 6%), median 50.5.
3. Noise floor, ns_rep, 5 launches of 8 prompts: 8/8 identical in every repetition, for both models on both GPUs. The spec divergences are therefore not run-to-run noise.
Cross-GPU, legacy ns, A40 vs A100: Qwen3-0.6B 18/64 identical (28.1%, CI 19 to 40%), median divergence at token 39.5. Qwen3-1.7B 4/64 (6.2%, CI 2 to 15%), median 68.5.
ed771bd:
1. A40 ns_rep: 8/8 identical in all 4 repetitions. A40 ns_nocache vs ns: 4/4.
2. torch vs ns: 0/64, median 69.5 (the fidelity axis).
3. A100 ns_rep is not run-to-run deterministic: 2/8, 0/8, 1/8 and 1/8 identical to r0 (median first divergence 113 to 238.5 tokens; survival at 512 tokens 0 to 38%). The same build is deterministic on the A40, and 3b0132d is deterministic on the A100.
4. Cross-GPU, ns on the A40 vs the A100: 0/64 identical (CI 0 to 6%), median divergence 43.5.

Caveats found while checking:
1. The runner treats a finished launch as done whatever its token count, so the full runs reused the smoke results for prompt p00: E1 on the A100 (ns, spec_k3 and spec_k5 on both models), legacy ns on the A40 (both models), and T7 ns, ns_nocache and torch. That is 11 launches, and the launch counts above are exactly the planned counts minus them. E1's p00 records hold 64 tokens instead of 512, and the analyzer compares the common prefix, so those pairs are judged on 64 tokens. p00 diverged within 64 tokens in every E1 pair in the smoke, so the E1 exact counts are unaffected. Still, the p00 records do not match the protocol.
2. ed771bd's demo decodes to max_seq_length (2048) whatever --max-new-tokens says, giving about 1200 to 2000 tokens per launch. Its "exact" columns cover that whole length. Its "survival at 512" column covers the protocol's 512 tokens.
3. T8's kernel checks (results/mpk_kernels/A100-PCIE-40GB.json) ran without a CUDA fault on the A100, but their numbers are not plausible. linear at M = 1 differs from M = 8 by up to 5.0, while the M = 8 output matches fp32 to within 0.008. That is wrong output from test mode, not rounding. Treat them as invalid, consistent with the test-mode regression recorded above.
4. E2 on 3b0132d (job 57836618, A100, 43 s) failed to build the runtime_kernel extension. nvcc's host compiler is RHEL 8's GCC 8, and torch's headers need GCC 9 or newer. The source also needs MIRAGE_BACKEND_USE_CUDA defined, which this commit's tests/runtime_python/setup.py does not pass. ROAR has gcc/12.2.0.

### 2026-11-30, incident: smoke records reused as full-run records, step 1 (fix)
What happened: the smoke profile (1 prompt, 64 tokens) and the full profile (64 prompts, 512 tokens) wrote to the same results tree, and run_mpk.py counted any launch with a returncode-0 record as done. The full runs therefore skipped every p00 launch the smoke had already run and kept its 64-token record. 11 launches were affected: T7 on ed771bd (A40, Qwen3-1.7B: ns, ns_nocache, torch), E1 on 3b0132d (A100: ns, spec_k3, spec_k5 for Qwen3-1.7B and Qwen3-0.6B) and legacy plain decode on the A40 (ns for both models). This follows the user's plan, which overwrites nothing.
Fix:
1. run_mpk.py counts a launch as done only if its record has returncode 0 and config.max_new_tokens equals the profile's token count. A successful record with another token count now stops the run and names the file, instead of being rerun over, so a shared tree cannot silently overwrite data.
2. The smoke profile writes to results/mpk_smoke by default (--out still overrides), and smoke.sbatch analyzes results/mpk_smoke.
3. e1_legacy.sbatch writes smoke runs to results/mpk_3b0132d_smoke and other profiles to results/mpk_3b0132d.
tests/test_run_mpk_arms.py checks the done rule and the default roots. The fixture in test_analysis.py's retry test now carries a config, as real records do. CPU suite: 70 passed.

### 2026-11-30, incident step 2: smoke records moved to their own trees
git mv moved every smoke-profile record (config.max_new_tokens = 64), with its log, to the same relative path in a smoke tree: 26 records and 52 files, all p00_mt_bench. Nothing was deleted or overwritten, and no destination existed.
1. results/mpk to results/mpk_smoke: 14 records from T4 and its retries on ed771bd, A40, every arm for Qwen3-1.7B and Qwen3-0.6B, including the failed spec_k3, ns_T16, ns_splitkv and ns_B4 records.
2. results/mpk_3b0132d to results/mpk_3b0132d_smoke: 12 records from the 3b0132d smokes (A100: ns, spec_k3 and spec_k5 on both models; A40: ns on both models, plus the failed spec_k3 and spec_k5 records).
The existing results/summary_smoke_A40.* and results/summary_e1_smoke_*.* were written before the move. They still describe those runs, but their paths point to the old locations.

### 2026-11-30, incident step 3: resume dry-run, 11 launches, then the resumes
slurm/jobs/resume_plan.sbatch dry-runs each affected job with its exact resume arguments (--retry-failed --dry-run).
1. A100 (job 57877501, p-gc-3010, 23 s): E1 plans ns, spec_k3 and spec_k5 p00 for each model, 3 + 3 launches with 229 skipped each. The T8 control plans 0, with 104 skipped.
2. A40: the A40 job (57877500) waited behind a reservation, with an estimated start of 2026-12-02, so it was cancelled. Paths depend only on the GPU name, so the same dry-run ran on the login node with run_mpk.gpu_tag set to the A40 values in the existing records ("NVIDIA A40", 8.6, 84 SMs). T7 plans ns, ns_nocache and torch p00, 3 launches with 169 skipped. Legacy ns p00 is 1 launch for each model, with 103 skipped each.
Total: 11 launches, all p00, which matches the 11 reused records exactly. The resumes were submitted with the normal --retry-failed resume.

### 2026-11-30, fix: E2 legacy build compiler
kernels_legacy.sbatch loads gcc/12.2.0, because torch extensions need GCC 9 or newer and RHEL 8 ships 8. It sets CC and CXX, and passes -DMIRAGE_BACKEND_USE_CUDA through NVCC_APPEND_FLAGS, because 3b0132ds tests/runtime_python/setup.py does not define it. The module stays loaded while the check runs, so the extension loads GCC 12s libstdc++. The partial build directory in scratch was removed before rerunning.

### 2026-11-30, E2 legacy build, second attempt
Job 57881153, A100 on p-gc-3040, FAILED after 1 min 45 s. GCC 12 and the backend define cleared the first errors. nvcc then failed in tasks/norm_linear.cuh:55, 56 and 85 with "division by zero", the same template arithmetic as the A40 spec_k5 failure. The standalone build does not define MPK_TARGET_CC, so runtime_header.h falls through to its default 96 KB MAX_SHARE_MEMORY_SIZE. The persistent kernel compiles on the A100 with -DMPK_TARGET_CC=80, which gives 160 KB.
Fix: kernels_legacy.sbatch adds -DMPK_TARGET_CC=80 to NVCC_APPEND_FLAGS, so the standalone kernels compile with the same budget E1 used on the A100. This failure has a different cause from the first (compiler version, then a missing define), so stop condition 3 does not apply.

### 2026-11-30, E2 on 3b0132d, standalone kernels: ran, results invalid (E2 stopped)
Job 57886461, A100 on p-gc-3001, 10 min 14 s, COMPLETED. The extension built with GCC 12, the backend define and MPK_TARGET_CC=80, and results/mpk_kernels/A100-PCIE-40GB-3b0132d.json exists. All six extend launches ran with no CUDA or launch error.
The numbers are not valid measurements:
1. single_batch_extend returned garbage: |verify - fp32| of 7.2e35 (s = 37, K = 1) and 2.0e34 (s = 300, K = 1), and NaN for K = 3 and 5. Only the first new K/V cache row matched decode.
2. single_batch_decoding matched the fp32 reference to 0.0013 at s = 300 but only to 0.30 at s = 37, so even the decode side is not reliable in this setup.
The standalone wrappers run, but they do not compute what the persistent-kernel tasks compute with the inputs as this harness feeds them. Finding the cause means debugging the old standalone wrapper code in mirage, which is outside the study, so E2 stops here. The kernel-level attribution of H2 remains open. The end-to-end E1 result and T9's margin analysis are the evidence for H2.

### 2026-11-30, Hopper on Modal: plan (approved by the user, capped at $15)
The user chose MPK on an H100 (Hopper, sm_90a) through Modal; a teammate is running Blackwell. The new experiments/mpk/modal_mpk.py builds one image per mirage build (ed771bd and 3b0132d), each in its own environment as on ROAR, and runs the same run_mpk.py and patch_demo.py on the same prompt file. The Ampere-only patches are not applied: the include patch touches only the Ampere header, and the link fix is only for GCC 8, while the image uses GCC 13. Qwen3 is public, so no Hugging Face token goes to Modal. The job is launched from the Mac that is already logged in to Modal, so no Modal token is stored on ROAR.
Plan:
1. Smoke on 3b0132d: 1 prompt, with ns and the spec arms.
2. E1 on 3b0132d: Qwen3-1.7B, 32 prompts at 512 tokens, with ns, ns_rep, spec_k3 and spec_k5.
3. ed771bd: ns and ns_rep, for run-to-run on Hopper.
Spend cap: function timeouts of 20 min for the smoke, 120 min for 3b0132d and 40 min for ed771bd. At about $3.95 per H100-hour, the worst case is about $12, under the $15 stop. Results go to the existing trees under the H100's GPU name.

### 2026-12-01, p00 incident: resumes done, step 4 (summaries and before and after)
The three resumes ran: 57881149 (E1, A100, p-gc-3026, 6 min 36 s), 57881150 (legacy ns, A40, p-ic-4012, 1 min 45 s) and 57881151 (T7, A40, p-ic-4008, 4 min 15 s), all COMPLETED. They added exactly the 11 planned p00 records. Each has returncode 0, config.max_new_tokens 512 and 512 token_ids. No token appears in any job or run log.
The summaries were regenerated: results/summary.md from results/mpk (276 records), and both summary_e1_full_*.md from results/mpk_3b0132d (672 records, now identical; the A100 copy had been written before the A40 legacy p00 records existed, so it showed 63 cross-GPU pairs). The "Failed launches" sections are gone from the full summaries because every failed launch in them was a smoke record, and those now sit in the smoke trees and their summaries.
Before (64-token smoke record reused) and after (512-token record), p00 only:
| pair | first divergence, 64 tokens | first divergence, 512 tokens |
|---|---|---|
| 3b0132d A100 1.7B spec_k3 / spec_k5 vs ns | 39 / 39 | 39 / 39 |
| 3b0132d A100 0.6B spec_k3 / spec_k5 vs ns | 19 / 26 | 19 / 26 |
| 3b0132d 0.6B ns A40 vs A100 | 26 | 26 |
| 3b0132d 1.7B ns A40 vs A100 | none (identical) | 102 |
| ed771bd A40 1.7B ns_nocache vs ns | none | none |
| ed771bd A40 1.7B torch vs ns | 14 | 14 |
| ed771bd 1.7B ns A40 vs A100 | no comparable record | 15 |
Effect on the headline numbers: E1 is unchanged (1.7B spec_k3 2/64, spec_k5 1/64; 0.6B 0/64 for both), as are torch vs ns (0/64) and 0.6B cross-GPU on 3b0132d (18/64). The only change is 1.7B cross-GPU on 3b0132d, which goes from 4/64 to 3/64: p00 matched for the 64 smoke tokens and diverges at token 102. The first-divergence percentage columns now have values where they showed n/a, because every pair now has two full-length records.

### 2026-12-01, Hopper on Modal: launched from ROAR, smoke passed
The Mac's local modal client kept being killed for low memory, so Modal now runs from the ROAR login node. The user supplied a short-lived token, which was written to /storage/work/sss6371/.modal.toml (chmod 600) through standard input, never as a command-line argument. .env sets MODAL_CONFIG_PATH to that file, because home is full. modal_mpk.py now also saves each run's filtered results to the mkparity-mpk-results volume under a run tag, and runs start with `modal run --detach`, so a lost client no longer loses the results. The earlier fixes (wheel in the build tools, and REPO resolved only on the local side) are included.
Smoke on 3b0132d (app ap-nY4cZNhdkWZHUzMFnUkWLM, tag 20261201-113412-3b0132d-smoke): NVIDIA H100 80GB HBM3, driver 620.70.06, cc 9.0, 128 workers. ns, spec_k3 and spec_k5 on p00 all return rc 0 with 64 tokens, at 3.83, 4.93 and 5.62 ms per token. spec_k3 first diverges from ns at token 39, as on the A100; spec_k5 is identical for all 64 tokens (on the A100 it diverged at 39). One prompt only, so this is a smoke result. Records are in results/mpk_3b0132d_smoke/NVIDIA_H100_80GB_HBM3. The full E1 (3b0132d) and ed771bd runs were then launched together, detached.

### 2026-12-01, T9 margins: script extended, run on CPU (job 57939809)
margin_at_divergence.py now takes --runs-b and --rep-b, so the two sides can be different GPUs or repetitions, and one fp32 forward pass gives the top-2 margin at every agreed position: each divergence margin is also reported as a percentile of its own prefix's margins. The comparisons are listed in experiments/margins/t9_pairs.txt, and margins.sbatch reads that file and skips outputs that exist. The fp32 replay does not depend on the run's GPU, so submit.sh gained --gpu none (no --gres) and T9 ran on a CPU node (p-sc-2337, 17 min 28 s) while the GPU queue sat behind a reservation. 12 comparisons, 12 files in results/margins, no prompt-length mismatches. Tests: 74 passed.
| comparison | divergences | median first div. | median fp32 margin | median prefix pct. | A / B is fp32 top-1 | margin > 1 |
|---|---|---|---|---|---|---|
| 3b0132d A100 1.7B ns vs spec_k3 | 62/64 | 64 | 0.25 | 1.0% | 30 / 18 | 16 |
| 3b0132d A100 1.7B ns vs spec_k5 | 63/64 | 88 | 0.22 | 0.9% | 30 / 17 | 11 |
| 3b0132d A100 0.6B ns vs spec_k3 | 64/64 | 50.5 | 0.15 | 2.5% | 31 / 17 | 13 |
| 3b0132d A100 0.6B ns vs spec_k5 | 64/64 | 50.5 | 0.13 | 1.2% | 23 / 25 | 8 |
| 3b0132d 1.7B ns A40 vs A100 | 61/64 | 69 | 0.17 | 0.5% | 27 / 19 | 14 |
| 3b0132d 0.6B ns A40 vs A100 | 46/64 | 39.5 | 0.15 | 0.8% | 20 / 11 | 13 |
| ed771bd A40 1.7B ns vs torch | 64/64 | 69.5 | 0.16 | 0.7% | 24 / 39 | 11 |
| ed771bd 1.7B ns A40 vs A100 | 64/64 | 43.5 | 5.96 | 30% | 50 / 14 | 43 |
| ed771bd A100 1.7B ns_rep r0 vs r1..r4 | 6, 8, 7, 7 of 8 | 113 to 238 | 3.4 to 7.9 | 30 to 49% | 13 / 13 total | 23 of 28 |
Reading: every 3b0132d divergence (E1 spec vs ns, and cross-GPU) and ed771bd ns vs torch sits on a near-tie, at about the 1st percentile of its prefix's margins, which is the rounding signature. ed771bd on the A100 does not: its divergences from the A40 and from its own repeats land on ordinary positions with fp32 margins of several logits, and the A40 side holds the fp32 top-1 50 times out of 64. Together with its run-to-run nondeterminism, this points to a fault in ed771bd on the A100 (likely a race), not rounding. The same code path on the A40 is deterministic, and 3b0132d on the A100 is not affected.

### 2026-12-01, Hopper: E1 on 3b0132d (H100), ed771bd patch, H200 note
E1 on 3b0132d (app ap-rMRZZttU0yIoQZbvOPAglE, about $5.40): 136 launches on an NVIDIA H100 80GB HBM3, all rc 0, 512 tokens. Records in results/mpk_3b0132d/NVIDIA_H100_80GB_HBM3. spec_k3 vs ns 0/32 (CI 0 to 11%), spec_k5 vs ns 0/32, median first divergence 31 for both. ns_rep r1..r4 vs r0: 8/8 each, so plain decode is deterministic on Hopper. ns H100 vs A100 0/32 (median 22), H100 vs A40 0/32 (median 40).
ed771bd on the H100 (app ap-7OtVNEnoU3cxKoci6zRqir, about $0.52) failed all 145 launches in about 6 s with rc -6: the transpiler aborts with "The number of arguments does not match the number of markers" for multitoken_paged_attention_hopper_impl. In src/kernel/task_register.cc the non-split Hopper attention call passes 15 template arguments (PAGE_STRIDE_ROWS is the 15th) to a format string with 14 markers. experiments/mpk/patches-hopper/hopper_attention_markers.patch adds the marker, and the ed771bd Modal image applies it before the build. The split-KV site at line 4560 also passes page_stride_rows into the ROTARY_DIM slot; our arms do not use split KV, so it is left alone and noted here. The failed output was moved, not deleted, to /storage/work/sss6371/modal_out/failed_ed771bd_h100_markers.
The patched smoke (ns, p00) returned rc 0, but Modal had upgraded the "H100" request to an NVIDIA H200; that record is kept in results/mpk_smoke/NVIDIA_H200 as a smoke result only. Both Modal apps now request "H100!", which disables the upgrade. The full ed771bd run (ns, ns_rep, 32 prompts, 40 min cap) was then launched on the H100.

### 2026-12-01, T10 Hazy: fixes, check run, full run launched
modal_app.py had the same container-side REPO bug as the MPK app, and a single 3 h timeout that alone could cost about $12; it now resolves REPO only locally, caps the function at 20 min for runs of up to 2 prompts and 50 min otherwise, saves files to the mkparity-hazy-results volume, and requests "H100!". python-dotenv was installed into the mkparity environment because `modal secret create --from-dotenv` needs it; scripts/modal_hf_secret.sh then set the Modal secret through a private temp file, and no token appears in any log.
Check run (2 prompts, 3 repetitions, 64 tokens; H100 80GB HBM3, Hazy 7309cec): mk r1 vs r0 1/2 identical, r2 vs r0 0/2, median first divergence about 28, so the Hazy megakernel is not run-to-run deterministic on the H100 even at this size. mk vs torch diverges at a median of token 2, which is early enough that a prompt or template mismatch has to be ruled out before reading it as numerical. Records in results/hazy/NVIDIA_H100_80GB_HBM3/e3_l2_r3_n64. The full run (32 prompts, 20 repetitions, 256 tokens) was launched. Modal spend before these two full runs: about $7.50; with both at their caps the worst case is about $13.40, under the $15 stop.

### 2026-12-01, Hopper: ed771bd full (ns, ns_rep) and T10 Hazy full
ed771bd on the H100 with the marker patch (app ap-... tag 20261201-155413-ed771bd-full): 72 launches, all rc 0, NVIDIA H100 80GB HBM3. Records in results/mpk/NVIDIA_H100_80GB_HBM3. ns_rep r1..r4 vs r0: 1/8, 2/8, 1/8, 1/8 identical (median first divergence 240 to 485), so ed771bd is not run-to-run deterministic on Hopper either. ns H100 vs A100 0/32 (median 39.5), H100 vs A40 0/32 (median 61).
Hazy full (tag 20261201-155427-e3_l32_r20_n256): 32 prompts x 20 repetitions x 256 tokens on the H100, 672 records in results/hazy/NVIDIA_H100_80GB_HBM3/e3_l32_r20_n256. Every prompt gave 20 distinct logit-hash streams out of 20. Token-level, mk rK vs r0 is identical on 3 to 10 of 32 prompts (for example r1 8/32, r16 3/32, r15 10/32), median first divergence about 52 to 85. H1's first part holds: the Hazy latency megakernel is not run-to-run deterministic.
Hazy torch arm: not usable. In the check run it matches mk at alternate positions (p00: equal at 0, 1, 2, 4, 6, different at 3, 5, 7), which points to PyTorchGenerator reusing KV-cache state left by the megakernel repetitions in hazy_repeat.py, not to a numerical difference. mk vs torch numbers are therefore not reported. The run-to-run result compares mk repetitions only and is unaffected; T9 replaces torch as the reference.

### 2026-12-01, T4 variant arms on Hopper: split-KV patch and smoke
On the A40 the variant arms fail for Ampere-only reasons (ns_T16: Ampere shared-memory static_assert; ns_splitkv: "Unsupported target CC: 86"; ns_B4: illegal memory access on the Ampere path). They test batch invariance (ns_B4) and the attention-tile mechanism behind H2 and H3 (ns_T16, ns_splitkv), so they were retried on the H100. The Hopper split-KV codegen (task_register.cc, line 4560) passes PAGE_STRIDE_ROWS into the ROTARY_DIM slot; experiments/mpk/patches-hopper/hopper_splitkv_rotary.patch inserts head_dim (full-dim RoPE, which Qwen3 uses) and the missing marker. The look-alike site at line 4002 is the non-Hopper split-KV task and is not touched. Smoke on the H100 (ns, ns_T16, ns_splitkv, ns_B4 on p00): all rc 0, records in results/mpk_smoke/NVIDIA_H100_80GB_HBM3. The full variant run (32 prompts, ns_B4 limited to 16 by its arm definition, 40 min cap) was launched.

### 2026-12-01, T9 margins, second batch (job 57945908) and Hazy support
margins.sbatch now accepts an optional ninth column "none" for no system prompt (Hazy) and only checks that the results directories exist, since Hazy keeps all arms in one directory. margin_at_divergence.py tokenizes the templated prompt without adding special tokens, as both runners do; this changes nothing for Qwen and gives the right length for Llama (0 prompt-length mismatches in every file).
| comparison | divergences | median fp32 margin | median prefix pct. | margin > 1 |
|---|---|---|---|---|
| 3b0132d H100 1.7B ns vs spec_k3 | 32/32 | 0.23 | 1.2% | |
| 3b0132d H100 1.7B ns vs spec_k5 | 32/32 | 0.28 | 1.4% | |
| 3b0132d 1.7B ns H100 vs A100 | 32/32 | 0.22 | 1.4% | |
| ed771bd H100 1.7B ns_rep r0 vs r1 / r2 | 7/8, 6/8 | 0.10, 0.10 | 0.7%, 1.5% | 0, 0 |
| ed771bd 1.7B ns H100 vs A40 | 32/32 | 0.12 | 0.9% | 6 |
| Hazy H100 Llama-1B mk r0 vs r1 / r2 | 24/32, 26/32 | 0.055, 0.068 | 0.9%, 0.8% | 0, 0 |
Reading: ed771bd's run-to-run divergences on the H100 are near-ties, unlike its A100 divergences (margins 3 to 8, 30 to 49th percentile). So ed771bd is nondeterministic on both the A100 and the H100, but only the A100 shows divergences that rounding cannot explain. Hazy's run-to-run divergences are near-ties, consistent with H1's bf16 store_add arrival order.

### 2026-12-01, T4 variant arms on the H100: full run
ed771bd with both Hopper patches (tag 20261201-164341-ed771bd-full): ns_T16 and ns_splitkv on 32 prompts, ns_B4 on 16 (its arm limit), 80 launches, all rc 0, NVIDIA H100 80GB HBM3. Records in results/mpk/NVIDIA_H100_80GB_HBM3/Qwen_Qwen3-1.7B/{ns_T16,ns_splitkv,ns_B4}.
| comparison | exact | median first div. |
|---|---|---|
| ns_T16 vs ns | 10/32 (CI 18 to 49%) | 435.5 |
| ns_splitkv vs ns | 2/32 (CI 2 to 20%) | 218 |
| ns_B4 rows 0..3 vs ns | 1, 0, 0, 1 of 16 | 197 to 265 |
| ns_B4 rows 1..3 vs row 0 (same batch, identical requests) | 1, 0, 1 of 16 | 193 to 306 |
Caveat: ed771bd is not run-to-run deterministic on the H100 (ns_rep vs r0: 1 to 2 of 8, median first divergence 240 to 485), so on this GPU a variant-vs-ns difference cannot be separated from run-to-run noise; ns_T16 vs ns (31%, median 435) sits inside that noise band. ns_B4's rows differing from each other inside one batch is consistent with the same nondeterminism. The clean test of the variants is the A40, where ed771bd is deterministic, which is why they are being fixed for Ampere next.

### 2026-12-01, T4 and T5 on Ampere: fixes in progress
The user asked for T4's variant arms and T5 to run on the Amperes too.
1. ns_splitkv: at ed771bd the Ampere split-KV kernels exist (tasks/ampere/multitoken_paged_attention_split_kv.cuh, merge_splitkv.cuh, and the "sm100" split-KV task emits exactly these), but python routes split-KV only for CC 90 and 100 and the Ampere task header does not include them. Their Hopper-only instructions sit behind MIRAGE_GRACE_HOPPER, and the norm and RoPE helpers they use are plain CUDA. experiments/mpk/patches/ampere_splitkv_routing.patch routes CC 80 and 86 to the existing tasks and adds the two includes; it adds templates only, so ns compiles the same code. Applied to the ROAR checkout.
2. ns_T16: the 32_64 attention variant needs more than the A40's 99 KB dynamic shared memory; the A100 allows 160 KB and T4 never tried it there. Smoke jobs 57949165 (A100) and 57949168 (A40) run ns, ns_T16, ns_splitkv and ns_B4.
3. ns_B4: illegal memory access on Ampere only (it runs on Hopper). compute-sanitizer cannot finish a persistent kernel, so slurm/jobs/b4_coredump.sbatch compiles with -lineinfo, enables GPU core dumps on exception and reads the faulting kernel, PC and line with cuda-gdb (job 57949630, A40, output in scratch only). Also noted in runtime.cc at ed771bd: the request_id condition has a bare `(TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100) ||`, which is always true, so every task gets request_id = bid.x; a candidate for multi-request faults.
4. T5 (E2 on 3b0132d): cause of the invalid numbers found. single_batch_extend reads token i at i * GLOBAL_QKVS_OFFSET = HEAD_DIM * (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * 8, the full qkv row of a model with 8 KV heads (Qwen3's layout inside the persistent kernel). The harness, like upstream's test_extend_w_norm.py (which prints but never asserts), passed a packed [K + 1, row] tensor, so the kernel read past it for every token after the first: hence one matching K/V row and outputs of 1e35 and NaN. kernel_parity_legacy.py now places token i at row 8 * i, adds histories 64, 65 and 100 to locate decode's 0.30 error at s = 37, records decode error per step and refuses to overwrite a results file. kernels_legacy.sbatch also runs upstream's two tests for reference, can run the check under compute-sanitizer memcheck (MKP_SANITIZE=1), and takes MKP_OUT_SUFFIX. Jobs 57950041 (-r2) and 57950042 (-r2-memcheck), A100. Tests: 76 passed.
The ROAR GPU queue is behind a reservation; Slurm estimates the A40 jobs at 2026-12-02 about 08:00 and the A100 jobs later that day.

### 2026-12-01, H3 on the H100 (3b0132d): does spec decode diverge because of the attention kernel or the k+1-row graph?
Two ablations, both in experiments/mpk/patch_demo.py for the 3b0132d build, run on Modal H100s:
1. ns_ext (`--decode-via-extend`): plain decode routed through single_batch_extend, the attention kernel spec decode uses to verify, so ns and spec share an attention kernel.
2. spec_k3_nacc / spec_k5_nacc (`--spec-never-accept`): spec decode with the prompt-lookup match forced to fail (experiments/mpk/patches-3b0132d-ablation/spec_never_accept.patch, behind -DMKP_SPEC_NEVER_ACCEPT). Every step still runs the k+1-row verify graph, but only row 0 is ever kept, so any divergence from ns comes from computing row 0 inside the k+1-row graph, not from accepting drafts.
Smoke (p00, 64 tokens; results/h3_smoke/): ns_ext == ns. spec_k3 and spec_k3_nacc both diverge from ns at token 39 and are identical to each other; spec_k5 and spec_k5_nacc both match ns over the 64 tokens. Latency confirms the ablation is active: spec_k3 4.92 ms/token, spec_k3_nacc 5.51 (nothing accepted), ns 3.82, ns_ext 4.16.
Full ns_ext (Qwen3-1.7B, 32 prompts at 512 tokens, tag 20261201-173459-3b0132d-full, results/mpk_3b0132d/NVIDIA_H100_80GB_HBM3/Qwen_Qwen3-1.7B/ns_ext):
| comparison | exact | median first div. |
|---|---|---|
| ns_rep vs ns | 8/8 | none |
| ns_ext vs ns | 0/32 | 49 |
| spec_k3 vs ns | 0/32 | 31 |
| spec_k5 vs ns | 0/32 | 31 |
| spec_k3 vs ns_ext | 0/32 | 37 |
| spec_k5 vs ns_ext | 0/32 | 39 |
Reading: 3b0132d is run-to-run deterministic on the H100 (8/8), so every row above is a real numerical difference. Switching decode to the verify attention kernel changes the output by itself (ns_ext vs ns, 0/32), and spec is no closer to ns_ext than to ns. Sharing the attention kernel is therefore not enough for spec to match plain decode: the k+1-row graph (the linear layers and norms run on k+1 rows) changes row 0's numerics too. ns_ext costs about 8% (4.15 vs 3.82 ms/token). The full never-accept run is below.
The smoke trees for these runs went to results/h3_smoke/{m2_decode_via_extend,spec_never_accept}/ because their ns and spec files would otherwise have replaced the original Hopper smoke files in results/mpk_3b0132d_smoke.

### 2026-12-01, H3 on Hazy: M1 (fixed-order fp32 down-proj combine) and a relaunch diagnostic
experiments/hazy/patches/m1_fixed_order_combine.patch (opt-in, -DMK_FIXED_ORDER_COMBINE): down-proj partials go to an fp32 [4, 2048] buffer and the last of the four reduction blocks to arrive adds residual + p0..p3 in index order. modal_app.py builds it as --variant m1.
M1 check (2 prompts, 3 reps, 64 tokens, results/hazy/NVIDIA_H100_80GB_HBM3/e3_m1_l2_r3_n64): repeats still differ, with logit hashes differing from step 0, like base.
New experiments/hazy/hazy_diag.py (modal_app.py::diag) relaunches the very same decode step (same token, position and KV cache) 10 times and hashes the logits, hidden_states and every layer's new K/V row, so state left by an earlier repeat cannot be the cause. Results in results/hazy/NVIDIA_H100_80GB_HBM3/diag_<variant>_p0.json.
| variant | FIXED_ORDER_COMBINE active | distinct logits / 10 | first layer whose K/V row differs |
|---|---|---|---|
| base | no | 10 | 1 |
| m1 | yes | 8 | 2 |
| cg (base, -Xptxas -dlcm=cg) | no | 10 | 1 |
| m1cg (m1, -Xptxas -dlcm=cg) | yes | 7 | 1 |
Reading:
1. A single decode step of base Hazy is nondeterministic from layer 0 on, which H1's down-proj store_add order predicts.
2. M1 is active and reduces it, but does not remove it. The same hash (c09f1c523799) recurs in 3 to 4 of 10 relaunches in both M1 builds, and the others differ, which looks like a remaining race rather than a second order-dependent sum. The source audit found no other cross-SM floating-point accumulation in the latency schedule.
3. The cg variants test one race candidate: the ops read hidden_states with plain ld.global (L1-cached on Hopper) after spinning on a volatile barrier, with no acquire fence. Keeping global loads out of L1 changes nothing, so stale L1 lines are not the cause.
So H1 holds for base Hazy, but fixing the down-proj order alone does not make Hazy deterministic. Finding the remaining race needs kernel-level work (candidates: the M1 combine's publication of the fp32 partials, and the read/write ordering of hidden_states between o-proj, upgate and the combine). The full M1 E3 run was not launched, because a nondeterministic M1 would not answer whether a fixed-order combine restores determinism.

### 2026-12-02, T4 variants on Ampere: ns_B4 and ns_splitkv fixed
experiments/mpk/patches/ampere_b4_splitkv_fix.patch (applied to the ROAR ed771bd checkout, mirage rebuilt incrementally by job 57970795) fixes three bugs:
1. ns_B4 illegal memory access. The core dump's real fault is the KV-cache write at tasks/ampere/multitoken_paged_attention_4_16.cuh:439. Every Ampere kernel_0.cu was instantiated with PAGE_STRIDE_ROWS = 897988541 = 0x358637BD, the float bits of 1e-6: python sends a variable-length parameter list (rotary_dim [8], eps bits [9], group_id [12], page stride [13]), but the Ampere TaskRegister::register_paged_attention_task still read a fixed 10-entry layout (group_id [8], stride [9]); the Release build skips its size assert. With one request only page 0 is used, so 0 x garbage = 0; with four, requests 1 to 3 write about 1.8 TB away. The register now reads the same layout as Hopper and uses the eps python sends (1e-6, the value it hard-coded before). The always-true `(TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100) ||` in runtime.cc is not the cause and is left alone: eagle3/mtp tasks rely on it.
2. ns_splitkv unspecified launch failure: the Ampere split-KV kernels call wg_sync<128>() from tasks/hopper/utils.cuh, which compiles to `brkpt` below Hopper. It now emits `bar.sync id, N` on every architecture.
3. ns_splitkv wrong output after position 256 (found once 2 was fixed): multitoken_paged_attention_4_16_split_kv.cuh splits KV columns over 4 warps and combines their max and denominator for the output, but each warp stored the chunk's log-sum-exp from its own partial values, racing on one slot. The merge weights chunks by that value, so output was right only with one chunk. One thread per row now stores the combined value. The sm100 split-KV task emits the same kernel, so Blackwell may share this bug (not tested).
ns_T16 on the A40 stays a hardware limit: the 32_64 kernel's K/V double buffers need 128 KB of shared memory, over the A40's ~96 KB. It runs on the A100.
Checks (A40, p00 smoke prompt, outputs in /scratch/sss6371/ampere_fix/): ns_B4 rc 0 on both models, and row 0 is identical to the unpatched Nov 30 A40 ns smoke over all 1947 tokens, so the patch does not change single-request decode and the committed Ampere ns results stand. ns_splitkv rc 0 on both models; first mismatch with ns at token 206 (1.7B) and 256 (0.6B), after the first KV chunk boundary, with fluent text.
Open: ns_B4 rows 1 to 3 diverge from row 0 at token 3 on both models (1.7B switches to Chinese right after "Okay"). Margin check job 57972066 (CPU, results/margins/ampfix__*) decides between a near-tie and a cross-request fault.
Full runs: 57972101 (A40, ns_splitkv and ns_B4) and 57972102 (A100, ns_T16, ns_splitkv and ns_B4), Qwen3-1.7B. T5 kernels resubmitted after a pipefail fix as 57970251 (-r2) and 57970252 (-r2-memcheck).

### 2026-12-02, H3: full never-accept run (H100, 3b0132d) and the Ampere B4 margin check
spec_k3_nacc and spec_k5_nacc, Qwen3-1.7B, 32 prompts at 512 tokens, 64 launches, all rc 0 (results/mpk_3b0132d/NVIDIA_H100_80GB_HBM3/Qwen_Qwen3-1.7B/spec_k{3,5}_nacc). Median ms/token: ns 3.82, spec_k3 3.02, spec_k5 3.37, spec_k3_nacc 5.47, spec_k5_nacc 6.32 (no draft is ever accepted, so the larger graph runs once per token).
| comparison | exact | median first div. |
|---|---|---|
| spec_k3_nacc vs ns | 0/32 | 31 |
| spec_k5_nacc vs ns | 0/32 | 31 |
| spec_k3_nacc vs spec_k3 | 9/32 | 181 |
| spec_k5_nacc vs spec_k5 | 6/32 | 141.5 |
In 28/32 prompts (k = 3) and 25/32 (k = 5), spec decode first leaves plain decode at exactly the position, and with exactly the token, that the never-accept run does. So spec decode's first divergence from plain decode does not depend on accepting drafts: it comes from computing the kept row inside the k+1-row verify graph. Together with ns_ext (sharing the verify attention kernel does not bring spec closer to plain decode), this places H3's divergence in the multi-row graph as a whole (row count changes the numerics of the linear layers, norms and attention), not in draft acceptance and not in the attention kernel alone. Accepted drafts add differences only later (nacc vs spec median 141 to 181). T9 margins for ns vs spec_k{3,5}_nacc and ns vs ns_ext: job 57973572.
Ampere ns_B4 rows 1 to 3 (margin check job 57972066, results/margins/ampfix__A40__*): at the first divergence (token 3) fp32 prefers row 0's token by 12.2 (0.6B) and 13.8 (1.7B) logits, where the near-ties in this study sit around 0.2. That is a cross-request fault on Ampere, not rounding. ns_B4 was taken out of the full Ampere runs (57972101 and 57972102 cancelled; now 57972214 A40 ns_splitkv and 57972215 A100 ns_T16 and ns_splitkv) until it is fixed.

### 2026-12-02, ed771bd on Ampere: lm_head out-of-bounds store found; Ampere ed771bd results rerun
Found while fixing ns_B4 rows 1 to 3. The Ampere CUTLASS linear kernel (tasks/ampere/linear_cutlass.cuh, the one compiled with MIRAGE_USE_CUTLASS_KERNEL=1) builds its output predicate from the first 8-wide vector only, and CuTe's copy_if indexes it per copied vector, so the second vector of a partial N tile is never masked. The lm_head runs as linear_kernel<bf16, B, 2400, ., 153600> with kTileN = 128, so each task's last tile writes columns 2400 to 2431, computed from B tiles whose loads were predicated off. For the last vocab task those are columns 0 to 31 of the next logits row (B >= 2: rows 1 to 7 lose ',' and '.', hence the Chinese full-width comma); for every other task they race with the next task's columns 0 to 31 in the same row, so even B = 1 can get a garbage logit at token ids 2400k to 2400k + 31, depending on timing. Fix: experiments/mpk/patches/ampere_linear_cutlass_store_pred.patch (one predicate per copied vector, reused by the epilogue; header only, no rebuild). With it, ns_B4 rows 1 to 3 match row 0 for 85 to 133 tokens instead of 3 (A40 jobs 57973478 and 57973479); the remaining splits read as word-choice near-ties (margins not yet checked).
Check against the existing T9 margin files (counting a divergence when either branch token is in 2400k..2400k+31, k >= 1, where chance is about 3%):
| comparison | margin > 1 in clobber range | margin <= 1 in range |
|---|---|---|
| ed771bd A40 ns vs torch | 11/11 | 4/53 |
| ed771bd ns H100 vs A40 | 6/6 | 0/26 |
| ed771bd ns A40 vs A100 | 4/43 | 0/21 |
| ed771bd A100 ns_rep r0 vs r1..r4 | 0/23 | 0/5 |
| all 3b0132d comparisons (no linear_cutlass.cuh) | 0/111 | 3/366 |
Reading: every large-margin divergence of ed771bd on the A40 is this bug, so the earlier "A40 is deterministic but disagrees with torch by large margins" reading is replaced: those large-margin disagreements are the lm_head overrun. The A100's large-margin run-to-run divergences are not in the clobber range, so the A100 fault is something else and stays open. 3b0132d is unaffected, so E1 and every 3b0132d result stand. Hopper and Blackwell use different linear kernels.
Rerun: all ed771bd Ampere arms into a new tree, results/mpk_lmfix, so the pre-fix trees stay as evidence: 57973649 (A40: ns, ns_rep, ns_nocache, torch, ns_splitkv, ns_B4) and 57973650 (A100: ns, ns_rep, ns_T16, ns_splitkv, ns_B4), Qwen3-1.7B. Jobs 57972214 and 57972215 were cancelled because the header changed while 57972214 was running; its ns_splitkv records in results/mpk/NVIDIA_A40 are of mixed provenance, are not committed and must not be used.

### 2026-12-02, T5 (E2 on 3b0132d) rerun: standalone extend still invalid, closed
Jobs 57970251 (-r2) and 57970252 (-r2-memcheck), A100, results/mpk_kernels/A100-PCIE-40GB-3b0132d-r2*.json. With tokens placed at the kernel's 8-row stride, single_batch_extend still returns 1.7e38 or NaN for K = 3 and 5 and differs from decode by 0.64 to 1.39 for K = 1; decode alone matches fp32 to 0.005 at s = 64 but only 0.30 at s = 37. compute-sanitizer memcheck: 0 errors. Upstream's own tests/runtime_python/test_extend_w_norm.py fails at this commit too (max diff 2.7e36 in two of its cases), and test_decoding_w_norm.py prints no result line. So the standalone extend wrapper at 3b0132d computes wrong values without any out-of-bounds access, in upstream's harness as in ours. E2 is closed: the kernel-level question it was meant to answer (is the verify attention kernel what makes spec differ?) is answered end to end by the H3 ablations instead (ns_ext and never-accept).
H3 margins (job 57973572): ns vs ns_ext median fp32 margin 0.26 (1.5th percentile), ns vs spec_k3_nacc 0.22, ns vs spec_k5_nacc 0.26, matching ns vs spec_k3 0.23 and spec_k5 0.28. The never-accept divergences are near-ties like the spec ones.

### 2026-12-02, correction: the A100 fault is the same lm_head overrun
The clobber-range check in the lm_head entry above used the A40 band (token ids 2400k to 2400k + 31) for the A100 too, and found 0/23. On the A100 the lm_head runs as linear_kernel<bf16, B, 1600, ., 153600> (96 tasks), so each task overruns into token ids 1600k to 1600k + 63. Rechecked from the existing T9 files, counting a divergence when either branch token is in the GPU's band (k >= 1):
| comparison | margin > 1 in band | margin <= 1 in band |
|---|---|---|
| ed771bd A100 ns_rep r0 vs r1..r4, 1600 band | 23/23 | 5/5 |
| ed771bd ns A40 vs A100, either GPU's band | 43/43 | 10/21 |
| all 3b0132d comparisons, 1600 band | 3/143 | 9/409 |
Reading: every A100 run-to-run first divergence of ed771bd, large margin or not, has a branch token in the A100 overrun band, against about 2% for 3b0132d. The A100 nondeterminism is the lm_head race, not a separate fault. On the A40 the race usually resolves the same way, which is why the A40 looked deterministic but wrong. The per-repeat median margins are 3.4 to 7.9; individual margins range from below 1 to 19.8. The rerun 57973650 (A100, results/mpk_lmfix) tests this directly: with the fix, A100 ns_rep should be deterministic.

### 2026-12-02, E1 extension on the A100 (3b0132d): H3 ablations on Ampere and the full k grid
Two gaps that ROAR can close at no cost:
1. The H3 ablations (ns_ext and never-accept) ran only on the H100, on 32 prompts and one model. On the A100 they run on the same 64 prompts and both models as E1, so they can be read against the existing A100 ns and spec records directly.
2. The evaluation's k grid is 1, 3, 5 and 7, and only 3 and 5 ran. run_mpk.py gains spec_k1, spec_k7, spec_k1_nacc and spec_k7_nacc. spec_k1_nacc is the sharpest H3 test: if a two-row verify graph already changes the kept row, row-count dependence starts at the first extra row.
The ROAR 3b0132d checkout already carries the never-accept patch, which changes nothing unless -DMKP_SPEC_NEVER_ACCEPT is set. At k = 7, norm_linear's tile on sm_80 is 32 (nonzero), but single_batch_extend's shared memory at EXTEND_NUM = 7 is unchecked at this commit, so the smoke decides whether k = 7 fits the A100.
Jobs: smoke 57981546 (A100, one prompt, ns ns_ext spec_k1 spec_k7 spec_k1_nacc spec_k3_nacc spec_k5_nacc spec_k7_nacc, both models), then full 57981547 (Qwen3-1.7B) and 57981548 (Qwen3-0.6B), afterok on the smoke, into results/mpk_3b0132d. Tests: 79 passed.

### 2026-12-02, ed771bd on Ampere after the lm_head fix: reruns, backfill, margins
Jobs: 57973649 (A40, p-ic-4012, 5 h 20 min) and 57973650 (A100, started early at 03:08, 1 h 49 min, COMPLETED), Qwen3-1.7B, into results/mpk_lmfix.
The A40 job ended FAILED with "done=0 failed=252": it was submitted with a relative --out, so every demo saved its tokens one level too deep (<arm>/results/mpk_lmfix/...) and the runner found none. Every launch returned 0. 550b78a makes --out absolute (the A100 job started after it and wrote correctly, done=248 failed=0). scripts/salvage_nested_demo.py (b096abf) backfilled the 252 A40 records from the nested files, copying the fields the runner stores and marking each with salvaged_from; a second pass finds all 500 records complete. The nested files stay in place.
scripts/split_batch_rows.py writes each row of ns_B4 as its own arm (ns_B4_row0..3) into results/mpk_lmfix_rows, 128 records, so the margin script can compare rows. Summary: results/summary_lmfix.md.
| comparison | exact | median first div. | margins (job 58002248) |
|---|---|---|---|
| A100 ns_rep r1..r4 vs r0 | 8/8 in all 4 | none | |
| A40 ns_rep r1..r4 vs r0 | 8/8 in all 4 | none | |
| A40 ns_nocache vs ns | 4/4 | none | |
| ns A40 vs A100 | 12/64 (was 0/64) | 225 (was 43.5) | median 0.11, max 0.4 |
| A40 torch vs ns | 0/64 | 79 (was 69.5) | median 0.12, max 0.5 (was 11 above 1) |
| A40 ns_splitkv vs ns | 3/64 | 290 | median 0.14, max 0.5 |
| A100 ns_splitkv vs ns | 3/64 | 239 | median 0.14, max 0.5 |
| A100 ns_T16 vs ns | 2/64 | 103 | median 0.13, max 0.4 |
| ns_B4 row 0 vs ns, A40 and A100 | 16/16 | none | |
| ns_B4 rows 1..3 vs ns, A40 | 7, 8, 8 of 16 | 125 to 224.5 | median 0.12 to 0.15, max 0.2 |
| ns_B4 rows 1..3 vs ns, A100 | 7, 7, 8 of 16 | 125 to 222 | median 0.10 to 0.17, max 0.3 |
Reading:
1. The A100 run-to-run nondeterminism is gone, which confirms that it was the lm_head race. ed771bd is now run-to-run deterministic on both Amperes.
2. No divergence in any post-fix comparison has an fp32 margin above 0.5: every one is a near-tie, as for 3b0132d. The overwrite bands now hold 0 to 1 divergences per comparison, at chance.
3. Batch invariance: in a batch of four identical requests, row 0 equals single-request decode bit for bit, and rows 1 to 3 differ from it on near-ties. A row's first divergence from row 0 falls on the same token on the A40 and the A100 in 15, 14 and 14 of 16 prompts, so the batch position changes the arithmetic deterministically: this is batch variance, not a race.
4. Split KV and the 32_64 attention tile (ns_T16) change the output by themselves (3/64 and 2/64 exact), on near-ties. This is the KV-tile mechanism behind H2 and H3, now measured on a deterministic build.
E1 extension smoke (57981546, A100): every new arm runs on Qwen3-1.7B, including k = 7. On Qwen3-0.6B, spec_k7 and spec_k7_nacc return token ids the tokenizer cannot decode (OverflowError in batch_decode), in the never-accept arm too, so it is not acceptance; it is recorded as a limit of the 3b0132d build. The dependent full runs were cancelled by the smoke failure and resubmitted: 58002165 (Qwen3-1.7B, all arms) and 58002166 (Qwen3-0.6B, without k = 7).

### 2026-12-02, mixed-provenance ns_splitkv records moved out of results/mpk
The rerun jobs end by regenerating results/summary from results/mpk, which picked up the uncommitted, mixed-provenance A40 ns_splitkv records from cancelled job 57972214 (0/33 vs ns). Those 69 files were moved, not deleted, to /storage/work/sss6371/quarantine/mixed_provenance_57972214/ns_splitkv, outside the repo, and results/summary was regenerated. It now also lists the H100 records, which had been committed without a summary refresh. The clean A40 and A100 split-KV results are in results/summary_lmfix.

### 2026-12-03, E1 extension on the A100 (3b0132d): results
Jobs 58002165 (Qwen3-1.7B, 7 arms, 6 h 53 min, 420 done, 28 failed) and 58002166 (Qwen3-0.6B, 5 arms, 4 h 22 min, 320 done). Summary: results/summary_e1_full_A100-PCIE-40GB.md. Margins: job 58104041.
| model | ns_ext | spec_k1 | spec_k1_nacc | spec_k3_nacc | spec_k5_nacc |
|---|---|---|---|---|---|
| Qwen3-1.7B exact vs ns | 1/64 | 2/64 | 3/64 | 1/64 | 1/64 |
| Qwen3-0.6B exact vs ns | 0/64 | 0/64 | 0/64 | 1/64 | 0/64 |
Spec decode and its never-accept twin leave ns at the same position with the same token in 51 to 53 of 64 prompts (1.7B, k = 1, 3, 5) and 57 to 59 (0.6B); spec vs never-accept then first differ at a median of 297 to 506 tokens. k = 1 never-accept already differs from ns, so one extra row in the verify graph changes the kept row.
spec_k7 and spec_k7_nacc (1.7B) failed on the same 14 prompts with token ids outside the vocabulary, and the other 50 leave ns at token 1: k = 7 output is broken from the first token. It is excluded (see bug 7 below).

### 2026-12-03, two more 3b0132d bugs found through the margins, and the k = 7 cause
The E1 extension margins showed 7 to 17 divergences per comparison with fp32 margins above 1. Splitting by prompt length explains all of them.
1. Bug 5, short sequences (single_batch_decoding.cuh and single_batch_extend.cuh): the K-side qk-norm and RoPE sit in an `else if` after the `kv_idx == 0` branch, so when the whole sequence fits in one 64-token KV chunk the new token's key is written without k-norm and RoPE. Every prompt under 64 tokens is corrupted while the sequence is under 64; 8 to 14 of 64 prompts (lengths 38 to 61) produce whitespace and mixed-language garbage on the A40, A100 and H100. ed771bd (a different attention kernel) has none. The pattern is still in current mpk, tasks/ampere/single_batch_decoding.cuh.
   With prompts of at least 64 tokens (49 of 64), ns_ext, every never-accept arm and every cross-GPU comparison have 0 divergences with an fp32 margin above 1 (max 0.3 to 0.7). The bug is deterministic and shared by both sides of each run-to-run pair, so the determinism results stand.
2. Bug 6, norm_linear tail atom: with 2 to 5 rows, rows >= 1 of the lm_head's last partial output atom (columns 1536 to 1599 of each 1600-column task) come out wrong. Accepted drafts come from rows >= 1, so on prompts of at least 64 tokens every remaining large-margin spec divergence (19 of 19 across GPUs and models) has a branch token in that range, where ns holds the fp32 top-1 and spec the fp32 second choice by 1.2 to 24 logits; near-tie divergences land there 0 to 8% of the time. Never-accept arms keep only row 0 and show none. From 6 rows on the A100 the shared-memory formula drops the atom to 64 columns, leaving no tail, which is why A100 spec_k5 is clean and H100 spec_k5 (224 KB, atom stays 128) is not.
3. Bug 7, 8 rows: at BATCH_SIZE 8 on sm_80 norm_linear's atom becomes 32 columns, which enables its NUM_WARPS_K = 2 reduction path; that path is wrong and not repeatable. This is the k = 7 failure.

### 2026-12-03, M2 localization: row invariance of the 3b0132d linear tasks (job 58105724)
experiments/mpk/row_invariance runs the five linear tasks of the Qwen3-1.7B decode graph (qkv, gate/up and lm_head norm_linear, o-proj linear, down silu_mul_linear) as single tasks with the generated template parameters at batch sizes 1 to 8, with other rows random or copies of row 0, each launch twice. Results: results/mpk_kernels/rowinv-3b0132d-A100-PCIE-40GB.json.
1. linear and silu_mul_linear: row 0 is bit-identical to batch size 1 at every batch size 1 to 8, and every launch repeats.
2. norm_linear (all three): row 0 bit-identical for batch sizes 1 to 7. At 8, row 0 differs by up to 16 and launches do not repeat (bug 7). lm_head with identical rows: rows >= 1 differ from row 0 at batch sizes 2 to 5 and match at 6 and 7 (bug 6).
So for k <= 6 the linear layers give the kept row the same bits whatever the row count, and the row-count dependence behind H2/H3 is in the attention kernel (single_batch_extend vs single_batch_decoding), not in the linear layers. This corrects the earlier reading that the linear layers and norms contribute.

### 2026-12-03, M2: opt-in patch and arms
experiments/mpk/patches-3b0132d-ablation/m2_row_invariant.patch, applied to the ROAR 3b0132d checkout, adds two opt-in defines:
1. MKP_EXTEND_AS_DECODE: single_batch_extend runs its EXTEND_NUM + 1 query tokens through single_batch_decoding one at a time, in order, at sequence lengths seq_len + t, each call writing its own K/V row first. Token t then gets exactly plain decode's attention arithmetic.
2. MKP_NORM_LINEAR_NO_TAIL: norm_linear picks an atom size that divides its output size (64 for the 1600-column lm_head task), so the tail atom of bug 6 never runs; warps still split only N, so B = 1 output should be unchanged.
patch_demo.py maps --spec-never-accept, --extend-as-decode and --norm-linear-no-tail to their defines; run_mpk.py gains ns_nt, spec_k3_nt, spec_k1_m2, spec_k3_m2, spec_k5_m2 and spec_k3_nacc_m2. Success criterion: spec_k*_m2 bit-identical to ns, and ns_nt identical to ns. Jobs: smoke 58109313, full 58109314 (1.7B) and 58109315 (0.6B), A100. Tests: the never-accept demo test now checks all three flags; 80 passed.

### 2026-12-03, batch position (ed771bd after the lm_head fix, A40, job 58105337)
ns_B2 and ns_B8 (16 prompts, Qwen3-1.7B): row 0 equals single-request decode in 16/16 at both sizes. Per row against row 0 (results/mpk_lmfix_rows):
| row | B = 2 | B = 4 | B = 8 |
|---|---|---|---|
| 1 | 7/16, median 125 | 7/16, 125 | 7/16, 125 |
| 2 | | 8/16, 224.5 | 8/16, 224.5 |
| 3 | | 8/16, 152 | 8/16, 152 |
| 4, 5 | | | 9/16, 8/16 |
| 6 | | | 14/16 |
| 7 | | | 16/16 |
A row's output depends on its index in the batch, not on the batch size, and row 7 behaves like row 0. full.sbatch now takes MKP_OUT and MKP_SUMMARY, so a run into another tree no longer rebuilds results/summary from results/mpk (the cause of the mixed-provenance row of 2026-12-02).

### 2026-12-03, Hazy: race audit, race fix, fp32 atomic combine, and E5 (Modal)
A source audit of Hazy 7309cec (subagent, read-only) found that no producer-to-consumer handoff through the global barrier counters has release/acquire ordering: the authors' fences are commented out at every TMA-store-then-atomicAdd signal (qkv, attention, o-proj, upgate), and no consumer has an acquire after its spin. It also found a base-only ordering bug: a down-proj block for range r waits only for upgate range r, then store_adds into hidden_states that other upgate ranges may still be reading; M1 removes it as a side effect. experiments/hazy/patches/race_fix.patch (on top of M1, opt-in) adds MK_RACE_FIX (fence.proxy.async + fence.acq_rel around every signal and wait, plus two syncwarps) and MK_FP32_ATOMIC_COMBINE (fp32 atomicAdd of the down-proj partials in arrival order, mutually exclusive with M1). modal_app.py gains variants rf, m1rf, fa and farf.
Relaunch diagnostic (10 relaunches of one decode step, p00):
| variant | distinct logits | first layer with differing K/V |
|---|---|---|
| base | 10 | 1 |
| rf (fences only) | 10 | 1 |
| m1 (fixed order only) | 8 | 2 |
| m1rf (fixed order + fences) | 1 | none |
| fa (fp32 arrival order) | 3 | 8 |
| farf (fp32 arrival order + fences) | 1 | 5 |
E3 at scale (32 prompts, 256 tokens; tags 20261203-111427 to -112209): m1rf r1..r3 vs r0 32/32 identical in tokens and in every step's logit hash (1 distinct hash stream per prompt, base 20/20); m1 11/32 tokens, 0 hash streams equal; fa 7 to 9/32; farf 12 to 13/32. Median seconds per 256-token run: base 0.428, m1 0.420, m1rf 0.466 (+9%), fa 0.399, farf 0.469.
E5, per-token agreement with fp32 on each run's own prefix (experiments/margins/fp32_agreement.py, jobs 58109738 and 58110857, 8192 tokens per Hazy variant):
| run | disagreement rate | median first disagreement |
|---|---|---|
| Hazy base (bf16 arrival order) | 1.26% | 43 |
| Hazy fa (fp32 arrival order) | 0.71% | 74.5 |
| Hazy m1 (fp32 fixed order) | 0.76% | 49.5 |
| Hazy farf | 0.95% | 72 |
| Hazy m1rf | 0.78% | 82 |
| MPK ed771bd A40 ns, after the lm_head fix (16384 tokens) | 0.81% | 78 |
| MPK 3b0132d A100 ns (16384 tokens, includes the bug 5 prompts) | 12.7% | 60 |
Reading: H1 holds and its mitigation works, but only with both parts: the fixed-order combine removes the order nondeterminism and the fences remove the visibility race; either alone leaves every relaunch different or 8 of 10. The cost is 9%, over H1's 2% criterion, and it comes from the fences. For H4, fp32 accumulation cuts the disagreement with fp32 by about 40% against bf16, while fixed vs arrival order makes no difference to fidelity: precision sets fidelity and order sets determinism. Modal spend for this entry: about $3.

### 2026-12-03, M2 full runs, 0.6B row invariance, the argmax tie-break, and Qwen3-8B
1. Row invariance of the Qwen3-0.6B tasks (job 58119310, results/mpk_kernels/rowinv-3b0132d-A100-PCIE-40GB-r2.json, kinds 5 to 9): same as 1.7B. o-proj and down give row 0 the same bits at 1 to 8 rows; the norm_linear tasks at 1 to 7, and 8 rows is bug 7.
2. M2 full runs (jobs 58109314 for Qwen3-1.7B and 58109315 for Qwen3-0.6B, A100, 64 prompts, results/mpk_3b0132d). Exact vs ns, median ms per token:
| arm | 1.7B | 0.6B | 1.7B ms | 0.6B ms |
|---|---|---|---|---|
| ns | | | 5.36 | 3.60 |
| ns_nt | 64/64 | 64/64 | 5.38 | 3.51 |
| spec_k3_nt | 2/64 | 0/64 | 4.31 | 2.66 |
| spec_k1_m2 | 27/64 | 21/64 | 5.03 | 3.36 |
| spec_k3_m2 | 22/64 | 10/64 | 5.62 | 3.74 |
| spec_k5_m2 | 23/64 | 9/64 | 6.92 | 4.39 |
| spec_k3_nacc_m2 | 22/64 | 10/64 | 9.42 | 7.28 |
spec_k3_m2 and spec_k3_nacc_m2 are token-identical on 64/64 for both models. Median first divergence vs ns: 233 to 242 (1.7B), 140 to 162 (0.6B). Exact match is the same on prompts under 64 tokens as on longer ones (1.7B k = 3: 8/15 and 14/49), so bug 5 is not the cause. spec_k1_m2 and spec_k3_m2 differ from each other, so a dependence on the row count remains.
3. The generated kernels of ns and the spec graphs differ only in the batch size of the tasks above and in the argmax: argmax_partial runs on 1600, 3200 or 6400 column chunks for ns, k = 1 and k = 3. Its warp reduction (`other_val > val`) keeps its own lane on an exact tie, so the winner of a bf16 tie depends on the chunking. argmax_lowest_index.patch adds MKP_ARGMAX_LOWEST_INDEX (ties go to the lower index; -1 sorts last); run_mpk.py gains ns_am and spec_k{1,3,5}_m2am, patch_demo.py --argmax-lowest-index. Jobs 58170755 (1.7B) and 58170756 (0.6B). Current mirage's Ampere argmax keeps the same tie rule (it only makes empty lanes lose), as does the Blackwell sampler.
4. Qwen3-8B, ed771bd after the lm_head fix: A100 ns_rep repeats 8/8 in all 4 repeats (job 58105374, arms ns and ns_rep only). On the A40 (job 58105373) every MPK build fails a static_assert on S_TOTAL_OFFSET <= MAX_DYNAMIC_SHARED_MEMORY_SIZE in multitoken_paged_attention_32_64.cuh: 8B's four query heads per KV head need more than the A40's 96 KB. Only the torch arm produced tokens there.
5. Hazy m1rf, correction to the entry above: the r5 tag holds 5 repeats, and r1 to r4 each equal r0 on 32/32 prompts in tokens and logit hashes.
6. E5 for the torch bf16 arm (Qwen3-1.7B, A40) and Qwen3-8B (MPK A100 ns, torch A40): job 58170832, CPU, 120 GB.

### 2026-12-04, M2 with lowest-index argmax ties: exact parity
Jobs 58170755 (Qwen3-1.7B) and 58170756 (Qwen3-0.6B), A100, 64 prompts, results/mpk_3b0132d.
| arm | 1.7B | 0.6B | 1.7B ms | 0.6B ms |
|---|---|---|---|---|
| ns_am vs ns | 14/64 | 3/64 | 5.35 | 3.62 |
| spec_k1_m2am vs ns_am | 64/64 | 64/64 | 5.04 | 3.42 |
| spec_k3_m2am vs ns_am | 64/64 | 64/64 | 5.69 | 3.89 |
| spec_k5_m2am vs ns_am | 64/64 | 64/64 | 7.19 | 4.25 |
With the argmax tie rule fixed, M2 spec decode is token-identical to plain decode at every k tested. The k dependence left after M2 was entirely the argmax tie-break; the tie rule itself changes plain decode (ns_am vs ns) only by picking the other of two equal bf16 logits. Cost over plain spec decode: 5 to 7% at k = 1, 33 to 45% at k = 3.
E5 additions (job 58170832): stock HF bf16 (torch arm, A40) 1.12% disagreement with fp32 for Qwen3-1.7B (median first disagreement 76) and 1.00% for Qwen3-8B (104); MPK ed771bd Qwen3-8B A100 ns 0.78% (110).

### 2026-12-05, Cohere megakernel (North Mini Code) on a Modal H100
Code read first: docs/cohere_audit.md predicts that decode is nondeterministic because O-proj and the MoE router use split-K 4 with bf16 `store_add` in arrival order, and that every other reduction is order-independent. The teammate harness on branch `cohere` (batch_invariance.py, synthetic weights) was not run; experiments/cohere/cohere_repeat.py drives upstream's own prefill + decode with the real checkpoint (CohereLabs/North-Mini-Code-1.0 @ d11e61a, cohere-megakernel @ 67d0b9c, CUDA 13.0.1, driver 620.70.06, 132 SMs). Greedy, eval64 prompts 0 to 31, 256 tokens. `split1` sets split-K 1 for O-proj and router through the tiling table, nothing else. Results in results/cohere/NVIDIA_H100_80GB_HBM3.
| run | batch-1 repeats vs r0, tokens | logit hashes | prefill | ms/token |
|---|---|---|---|---|
| stock, 5 reps | 42/128 | 0/128 | 128/128 | 4.15 |
| split1, 5 reps | 128/128 | 128/128 | 128/128 | 4.69 |
1. Stock: every prompt gives 5 distinct logit-hash streams out of 5 and logits differ from the first decode step; prefill is identical every time. Token streams: 1 to 5 distinct per prompt, median first divergence 88. The 86 divergences sit at fp32 margins of 0.010 to 0.723 (median 0.106), at a median 1.5th percentile of their generation's margins: near-ties.
2. split1 is bitwise run-to-run deterministic at 12.5% cost. The audit's two combines are the whole cause.
3. Batch of 8 (same prompt in all rows, 2 reps): stock rows match batch 1 on 7 to 10 of 32 and all 8 rows agree with each other on 7/32 prompts; split1 rows agree with each other on 32/32 and match batch 1 on 30/32 for every row (median first divergence 115.5). The 2 left come from the batch-8 tiling (MoE prefetch stages and attention splits differ from batch 1): p06 at margin 0.060; p03 is not classified (the stock reference has a different prefix there). ms/token at batch 8: stock 9.39, split1 8.53 (one run each).
4. Teacher-forced verify (stock): the torch/Triton prefill path's argmax equals the megakernel's token at 5983 of 6061 positions (98.71%); 9/32 prompts agree everywhere. 77 of 78 mismatches are near-ties (margin 0.001 to 0.723); one, p01 step 229, has margin 2.13 and is not yet explained (an expert-routing flip would fit, unconfirmed).
5. The first full stock run died out of memory in the verify step (an fp32 copy of the embedding next to the KV arena) after one prompt; it was fixed (vocab slices) and rerun. Modal spend for this entry: about $5.
6. Expert routing, megakernel vs prefill path (experiments/cohere/cohere_router_diag.py, results/cohere/NVIDIA_H100_80GB_HBM3/router__20261205-005905): p01, p30, p04 and p03 (the prompts with the most verify mismatches), 256 tokens, stock and split1. Each decode launch's `topk_experts` is captured and compared, layer by layer, with the prefill path's top-k from upstream's trace hook on the same tokens.
| | stock | split1 |
|---|---|---|
| positions with at least one MoE layer routed differently | 932/1020 | 897/1020 |
| layer-positions routed differently | 11.0% | 10.9% |
| differing layers with one expert swapped | 95% | 94% |
| router-logit gap at the k-th boundary where sets differ, median (max) | 0.023 (0.60) | 0.023 (0.76) |
| token mismatches | 17 | 23 |
| layers differing per position, mismatch positions vs all | 5.24 vs 5.26 | 4.48 vs 5.23 |
The two paths disagree on an expert somewhere in the stack at 90% of positions, almost always one expert at a router near-tie, and the next token survives it: mismatch positions carry no more routing differences than others. The largest-margin mismatch in this run (p04 step 185, margin 1.02) has 17 layers routed differently, the 96th percentile; p01 step 229 (margin 2.13 in the full run) did not recur, since stock decode is nondeterministic. split1 changes neither the routing differences nor the mismatch rate: it fixes determinism, not prefill/decode parity. Two launches failed on indexing bugs in the diagnostic before it compared anything; Modal spend for the three launches about $2.

### 2026-12-05, bugs 6 and 7 at current mirage (12b0502): not reachable
Current tasks/ampere/norm_linear.cuh is the 3b0132d kernel unchanged except for the name of the shared-memory constant, so the tail-atom and NUM_WARPS_K paths are still in the file. But tasks/ampere/task_header.cuh no longer includes norm_linear.cuh or silu_mul_linear.cuh (both include a `common.h` that does not exist in the persistent-kernel tree, so they no longer compile there), and the Qwen3 builder emits every fused norm + linear as a separate rmsnorm_layer and linear_layer (CUTLASS linear on Ampere). The row-invariance jobs against 12b0502 (58270525, 58270530) failed at compile time for that reason. Bugs 6 and 7 are recorded as not reachable at head and not filed; the harness include changes made for this check are reverted.

### 2026-12-05, Cohere: batch-independent tiling and speculative decoding verified inside the megakernel
Weights re-downloaded to mkparity-nmc-weights (56.8 GiB). `--variant fixed` (cohere_repeat.py) is split1 plus MoE prefetch 0 at every batch size and 2 attention splits for every row, layer and length. experiments/cohere/cohere_spec.py rebinds a batch-1 prefill's KV into a batch-(k+1) handle, aliases rows 1..k to row 0's pages and verifies k prompt-lookup drafts (ngram 3) in one launch; k = 0 is plain decoding through the same loop.

1. Smoke (results/cohere/NVIDIA_H100_80GB_HBM3/spec_fixed_k0137_l2_n64): 2 prompts, 64 tokens. k = 1, 3, 7 token- and logit-identical to k = 0; k = 0 identical to upstream's run_mk_decode_from_prefill in tokens and every step's logit hash.
2. fixed_bs8_l32_r2_n256: repeats 32/32 (tokens and hashes), 8 rows identical 32/32, rows equal batch 1 on 30/32. p03 and p06 differ from decode step 0 (bootstrap token equal), as with split1. Median ms/token 4.70 at batch 1, 7.89 at batch 8.
3. spec_fixed-split1_k0137_l32_n256: fixed, k = 1/3/7: tokens 32/32, logits 32/32 each, 4.67/4.83/5.15 ms/token vs 4.69 plain, 0.16/0.23/0.26 accepted drafts per launch. split1: logits 31/32 at every k, tokens 32/32, 32/32, 31/32 (first diff 182 at k = 7).

Reading: the batch-8 decode kernel with the fixed tiling is bitwise batch-1-equivalent (spec rows at batch 2, 4, 8 from a batch-1 prefill match on all 32 prompts, p03 and p06 included), so the two batch-8 mismatches in run 2 come from the batch-8 torch prefill. Verify inside the megakernel gives exact parity with no kernel change; the batch-independent tiling is required. Modal spend for this entry about $4, about $31 in total.

### 2026-12-05, Cohere: cross-batch dependence and sampling temperature
Motivation: Quantamination (Foerster et al., arXiv:2604.26505) recovers co-batched users' tokens through per-tensor dynamic activation quantization. The megakernels here are bf16 with no activation quantization, so its mechanism cannot be reproduced; the question asked instead is whether anything shared across batch rows makes one row's output depend on the others. Hazy's kernel is built for batch 1 and MPK returns only tokens, so both experiments ran on Cohere. Weights re-downloaded to mkparity-nmc-weights.

New code: experiments/cohere/cohere_xbatch.py (row 0 a probe, other rows neighbours, each row prefilled at batch 1 with upstream's nmc_prefill_into_slot into a batch-K handle, upstream's ragged decode loop, row 0's logits hashed every step); cohere_spec.py --temps/--seed/--plain-reps (seeded Gumbel-max sampling with noise keyed by seed, prompt and output index, so plain and speculative decoding share it; --plain-reps 2 adds a rerun). Both drivers now rewrite their JSON after every record.

1. Smokes (Modal H100, launched from the laptop): spec_stock_k03_l1_n48_T0-1_pr2 (T = 1 changes 39 of 48 tokens from greedy; plain and k = 3 share tokens) and xbatch_split1-fixed_bs2_p1_s2_n16 (split1 row 0 changes with a 3,000-token neighbour, fixed does not).
2. The first two full runs, also launched from the laptop, were cancelled after 20 minutes when the local Modal client was killed with the tool shell that started it, `--detach` notwithstanding; the drivers then wrote JSON only at the end, so nothing was saved (about $2.60). A second laptop launch in its own session died after 4 minutes when the Claude Code process exited (about $0.60). Both runs were then launched from ROAR (submit01) with setsid nohup; logs in /storage/work/sss6371/cohere-logs/{temp,xbatch}_full.log.
3. xbatch_stock-split1-fixed_bs28_p16_s6_n64 (23 min): 16 probes, batch 2 and 8, 64 tokens, per probe and batch size 2 same-neighbour trials, 6 same-length other-content sets, 6 other-length sets (3 with one row of 1,500 or 3,000 tokens). Row 0 identical to the reference: fixed 32/32 same, 192/192 content, 192/192 length, 32/32 alone. split1: 32/32, 192/192, length 96/96 with the longest row under 1K and 0/96 with a row in the 2K or 4K bucket, 32/32 alone. stock: 0 everywhere, 14 distinct streams in 14 trials (median).
4. spec_stock-split1-fixed_k03_l32_n256_T0-0.3-0.7-1_pr2 (20 min): 32 prompts, 256 tokens, T = 0, 0.3, 0.7, 1, k = 0 and 3 and a plain rerun. stock rerun tokens identical 9/10/8/10 of 32, logits 0/32 at every T, median first divergence 83/77.5/78/59.5; stock k = 3 vs plain 8/9/11/12 of 32. split1 rerun 32/32 everywhere; k = 3 vs plain tokens 32/31/32/31, logits 31/32 at every T (first diffs 183 and 177). fixed: 32/32 tokens and logits for rerun and k = 3 at every T. ms/token plain about 4.1 stock, 4.8 split1 and fixed; 0.20 to 0.24 accepted drafts per launch.

Reading: content does not reach another row's output; length does, through the context bucket the longest row selects (stock attention policy), and the batch-independent tiling closes it. Temperature does not change how often nondeterministic logits change the text, and with the fixed tiling speculative sampling is exactly lossless. Modal spend for this entry about $7, about $38 in total.


### 2026-12-06, cleanup: Cohere weights deleted, docs consolidated on main
The mkparity-nmc-weights Modal volume (North Mini Code 1.0, 56.8 GiB) was deleted after the cross-batch and temperature runs; `modal run experiments/cohere/modal_app.py::download` recreates it. The results volumes (mkparity-cohere-results, -hazy-results, -mpk-results) and mkparity-hf-cache are kept. Modal spend for the whole study: about $38.

main now carries three documents: README.md, docs/findings.md and results/README.md. The Cohere audit and the upstream list were folded into findings sections 7 and 6, the abstract and timeline were dropped, and this run log lives on the lab-notebook branch only.

### 2026-12-06, latency overheads recomputed from the records; two figures corrected
The findings quoted each fix's latency cost, but no file in results/ held the costs and no script recomputed them. scripts/overheads.py (CPU only) now reads the committed MPK, Hazy and Cohere records and writes results/overheads.csv and results/overheads.md: per-arm medians, each comparison over the prompts both arms share, and a prompt-level bootstrap interval (random.Random(0), 4000 resamples). Every expected value reproduced exactly.

1. Cohere split-K 1 costs 13%, not 12.5% (stock 4.149 against split1 4.691 ms/token, +13.1%, interval +12.7 to +13.4%). The 12.5% in the 2026-12-05 entry above is left as it was recorded; the medians it was computed from, 4.15 and 4.69, give 13%.
2. Cohere speculative decoding with the fixed tiling runs at 4.81 and 5.13 ms/token at k = 3 and 7, not 4.83 and 5.15 as recorded in the 2026-12-05 entry above. Against k = 0 in the same run that is +2.7% (interval -1.0 to +5.3%) and +9.4% (+6.7 to +13.3%), so "3 to 9% slower above k = 1" stands.
3. The other quoted costs reproduce: MPK row-invariant verify with lowest-index ties +5.4% and +6.6% at k = 1, +32.6% and +44.5% at k = 3 (1.7B and 0.6B, A100), Hazy fixed-order combine with fences +8.9% (H100).
4. MPK kernel_seconds is the wall time of mpk.compile() at 3b0132d: task-graph code generation, an uncached nvcc build, module load and the runtime init. Its medians per arm are in results/overheads.md.
5. Caveats recorded there: timing across sessions moves by a few percent (split1 timed 4.69 and 4.94 ms/token in two sessions, stock 4.15 and 4.17), and the Cohere batch-8 speedup of the fixed tiling over stock (-16.0% per step) comes from one run per prompt and is not claimed as a result.

docs/findings.md and README.md on main were corrected to match; see results/overheads.md for every number.
