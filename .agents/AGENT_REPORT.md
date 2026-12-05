# Agent report — Cohere megakernel batch-invariance testing

Handoff document. Written 2026-11-29. Covers one working session on the
`megakernel-parity` repository.

**One-line state:** two files were added at commit `720d46f` that let you measure
batch invariance and determinism in the Cohere megakernel on an H100. Neither has
ever been executed. No GPU measurement of any kind has been taken yet.

---

## 1. What was asked, and how the goal moved

The request evolved over the session. Recording the path matters, because three
directions were explored and abandoned for concrete reasons, and a future agent
should not re-litigate them.

| Ask | Outcome |
|---|---|
| "What megakernel tests can run on my RTX 5060?" | None. See §3. |
| "Run batch-invariance megakernel tests on the 5060" | Not possible with a real megakernel. See §3. |
| "Port the Cohere megakernel to the parity framework" | Started, then abandoned — it was CPU-emulation scope, not what was wanted. |
| "Port the Cohere megakernel to Blackwell and run it" | **Infeasible.** See §4. |
| "Vendor the Cohere megakernel into `src/`, target Hopper" | Started, then abandoned as unwanted infrastructure. Valuable API findings preserved; see §6. |
| **"Test batch invariance with robust tests on the Cohere MK"** | **Delivered.** See §5. |

The final scope is deliberately narrow: tests only. No vendoring, no adapter
package, no provenance paperwork, no documentation deliverable, no changes to
`pyproject.toml` or to any existing file.

---

## 2. What is committed

Commit `720d46f` on `main` (parent `23d0e6c`). Two new files, 2,170 insertions,
nothing else modified.

```
experiments/cohere/build_cohere_h100.sh    316 lines
experiments/cohere/batch_invariance.py    1854 lines
```

### `build_cohere_h100.sh`
Run on the H100 to go from nothing to a working build. Clones
`cohere-ai/cohere-megakernel` at pinned commit
`67d0b9ca22ea3652796b715d1d1863459e0e2c3c` with submodules (ThunderKittens
`0a3ce9a949fb520ba10cda09cb5ffad7f6a1cc0a`, nanobind
`e889bcecf39ef6c4cb1b21fb59a97939b3555623`), asserts both SHAs, preflight-checks
the toolchain, installs Python deps, builds with CMake/Ninja, and verifies
`build/libmk_release.so` and `build/mk_ext.abi3.so` exist.

It installs `triton` explicitly. Upstream's `requirements.txt` omits it, but
`src/prefill/torch_prefill.py` imports it at module scope; upstream gets away
with the omission because the Linux torch wheel bundles it. `fastapi`,
`uvicorn` and `cohere-melody` are skipped (only `src/serving/` needs them), and
FlashAttention-3 is not needed for the synthetic path.

### `batch_invariance.py`
Three experiments, in this order because the first gates the other two:

- **(a) `noise_floor`** — run-to-run determinism. One fixture, one token, N
  repeated launches (default 20), every logit row compared bitwise against
  launch 0. A difference in (b) or (c) only counts if it exceeds this floor.
  Mirrors `docs/evaluation.md` §4.1.
- **(b) `batch_width`** — the headline experiment. For k in {1,3,5,7}, the same
  logical window token is scored at batch width 1 and at width k+1, compared
  bitwise.
- **(c) `sm_count`** — the same work at several `--num-sms` values, compared
  bitwise. Queries the device for its SM count rather than assuming 132, since
  PCIe H100 has 114.

Metrics per comparison, matching `docs/evaluation.md` §2: fraction of logit rows
bit-identical, max absolute difference, max ULP difference, argmax flip rate,
and top-2 margin at each flip. Proportions carry 95% Wilson intervals. Output is
one JSON file (default under `results/cohere/`) plus a human-readable table on
stdout.

---

## 3. Why nothing megakernel-related runs on the RTX 5060

The local GPU is an **RTX 5060 Laptop, compute capability sm_120, 8151 MiB**,
driver 592.25, CUDA 13.1.

- **Cohere megakernel** — hard-gated to Hopper. `CMakeLists.txt:5` sets
  `CMAKE_CUDA_ARCHITECTURES 90a`; `src/decode/runtime.cu:329-330` JIT-compiles
  with `KITTENS_HOPPER` and `arch=compute_90a,code=[compute_90a,sm_90a]`;
  `BUILD_AND_RUN.md:64` requires Linux plus `sm_90a`.
- **Hazy megakernels** — H100/B200 only; the `mk-v2-llama` branch needs
  B200/B300 (`docs/plan.md` §3.1).
- **MPK** — rejects sm_120 in `linear_layer`, and its runtime header selects a
  207 KB shared-memory budget for any capability ≥ 9.0, which consumer Blackwell
  cannot provide (`docs/plan.md` §3.2).

What the 5060 *can* run: the repo's entire pytest suite and the emulator
experiments (all CPU), and `harness/parity_hf.py` on GPU once a CUDA torch is
installed. See §8.

---

## 4. Why the Cohere kernel cannot be ported to sm_120

Asked for and investigated; infeasible. Do not retry without a very different
plan.

1. **No `wgmma` on sm_120.** `gemm-n8-wgmma.cuh` is the GEMM core and is built on
   warpgroup async MMA, introduced with `sm_90a`. Consumer Blackwell reaches its
   tensor cores through `mma.sync`. NVIDIA's own docs gap is filed as
   [mma.sync on SM 12x missing from the MMA chapter](https://github.com/NVIDIA/cuda-rust/issues/1824);
   `sm_90a` is treated as
   [Hopper-specific rather than a baseline newer chips inherit](https://forums.developer.nvidia.com/t/thread-block-clustering-in-blackwell-gpus/320471);
   the failure mode is the one
   [AlphaFold hit on Blackwell](https://github.com/google-deepmind/alphafold/issues/1121).
2. **ThunderKittens.** The submodule is empty in the local clone, so it could not
   be assessed directly; no evidence of consumer-Blackwell support upstream, and
   its Blackwell work targets datacenter `sm_100a`. The Hopper path also uses TMA
   features including multicast, which
   [sm_120 does not support](https://github.com/NVIDIA/cuda-rust/issues/966).
3. **Shared memory.** H100 offers ~227 KB dynamic smem/SM; sm_120 offers ~100 KB.
4. **VRAM.** 8 GB cannot hold the model regardless of kernel.

**The deeper objection, which matters even if the port were cheap:** rewriting
the GEMM to `mma.sync` and re-budgeting shared memory changes tile widths,
split-K counts and accumulation order — precisely the variables that determine
reduction order and therefore batch invariance. A successful port would measure
*the port's* batch invariance, not Cohere's. That is not evidence for a claim
about Cohere's kernel.

If a Blackwell megakernel result is genuinely required, **MPK is the viable
target, not Cohere**: it has an Ampere path using `mma.sync`, its Ampere kernels
already fit under 100 KB smem, and `docs/plan.md` §6 already budgets "a timeboxed
MPK port of about 2 days in week 3." That assessment is the project team's, taken
from `plan.md`; it was not independently verified in this session, and the MPK
repo is not present locally (`slurm/setup.sh` on the `gpu-runbook` branch clones
it at pinned commit `ed771bd`).

---

## 5. The three findings that make the test trustworthy

These are the reason `batch_invariance.py` is 1,854 lines and not a thin wrapper.
Anyone modifying it should understand them first.

### 5.1 The fixture can produce a false divergence

Upstream's synthetic fixture is neither reproducible nor batch-width
independent:

- `make_fast_nmc_weights` draws through `torch.empty(...).normal_(0, 0.01)` on
  the **unseeded global RNG**.
- `make_synthetic_kv_prefill` refills the **entire** shared K/V arena, and that
  arena is a **process-global singleton** whose block count comes from **free
  VRAM** (`_vram_sized_block_count`, `src/kv/pool.py`).
- The width-1 and width-(k+1) page tables map the same logical position to
  **different physical blocks**.

So identical random draws into a differently-mapped arena still yield different
attended content. Run it naively and you measure the fixture, not the kernel.

**Invariant I**, which the script establishes rather than assumes: the K/V content
attended at (layer, logical position) is identical across every arm, independent
of batch width, arena size and page mapping; weights are bit-identical across
every arm; and no arm consumes K/V produced by a previous launch.

How it holds: weights are built once per process after `torch.manual_seed(seed)`
and shared by every arm. `DeterministicKvFill` generates page content from a CPU
`torch.Generator` seeded by `(seed, layer, logical page)` — keyed by **logical
position**, never by draw order, arena size, row index or batch width — and
scatters it through the page table. The key excludes the row index deliberately,
so row 0 of the narrow arm and row j of the wide arm agree. After filling, each
row's live window is gathered back out and fingerprinted; the two arms'
fingerprints are asserted equal *before any logit difference is believed*. A
mismatch is reported as `"status": "fixture-mismatch"`, never as a kernel
divergence.

### 5.2 A confound that bounds what a result can claim

`default_nmc_tiling_for_bs` is parameterised by batch: `moe_prefetch_stages` is 0
at batch 1 and 1 otherwise, and the tiling is the JIT cache key. **The width-1
and width-(k+1) arms therefore run different compiled kernels.** This cannot be
equalised without modifying upstream.

It is defensible — a real speculative verify step would use the wide tiling
anyway — but a divergence is between two whole configurations that differ in
batch width *and* in everything the tiling derives from it, not a pure
batch-width delta. Both arms' `moe_prefetch_stages` and `tiling_key` are recorded
in every JSON record. **This caveat belongs in any write-up of the results.**

### 5.3 The launch sequence can hang

`run_mk_decode_from_prefill` is deliberately bypassed: it draws a fresh random
`sampling_seed` per call, and its timeout path calls `sys.exit(124)`, which is
unacceptable inside a test. The script drives the launch directly, and the call
order is not negotiable:

```
schedule._activate_nmc_decode_variant(state, context_len=...)   # else active_variant stays None
registry.jit_handle_for(variant)
prefill.kv_cache.step_decode_positions(positions, row_active)   # must precede the refresh
schedule._refresh_attn_drain_queue(state, cache_seqlens=positions)
schedule._reset(state)                                          # zeroes lm_logits
schedule._seed(state, weights, cfg, tokens)
schedule._launch_nmc_decode(handle=handle, state=state, device=...)
```

Omitting `_refresh_attn_drain_queue` leaves `desc.attn_queue_len` stale, which
upstream's own comment says makes the combine wait **hang**.

`state.tensors["lm_logits"]` is `[batch, vocab]` bf16 **scratch** and must be
cloned immediately, because the next `_reset` zeroes it. Comparison is on bf16
bits; fp32 is used only to report difference magnitudes and top-2 margins.

### 5.4 Two smaller details worth preserving

- **Recompile trap.** A fresh fixture per window index means a fresh registry,
  and registries own their `jit_handles` dict — so the naive implementation
  recompiles `runtime.cu` (slow) for every fixture. The script injects cached
  handles by tiling key before `ensure_jit_handles` runs.
- **Localization set.** Stage attribution walks
  `x_raw, x_resid, o_partial, lse_partial, x_attn, router_logits, topk_scores,
  moe_x, moe_hidden, moe_down_out, x_ffn, lm_logits`. It deliberately does **not**
  walk `_RESET_NAMES`, which is 36 entries dominated by barriers and task cursors
  (`bar_qkv`, `moe_up_task_head`, `expert_counts`, …) that are *expected* to
  differ across batch widths. `o_partial`/`lse_partial` have leading dim
  `max(1, num_sms)` and are compared only between arms sharing `num_sms`.

---

## 6. Semantics: what is and is not being measured

This is **batch-width invariance at a fixed query row**. It is **not** the
verify-vs-decode axis of `harness/parity_hf.py`, and the two must not be
conflated in any report.

`parity_hf.py` compares "one forward with k+1 query rows" against "k+1 forwards
with one query row each". The Cohere megakernel cannot express the former: it is
decode-only and processes exactly one query row per sequence per launch, with
`SUPPORTED_BATCH_SIZES = (1, 2, 4, 8)`. The faithful translation maps the k+1
window positions onto the **batch** dimension. Every JSON record carries
`"verify_semantics": "batch-width"`.

k=5 needs width 6, which is unsupported: the arm launches at width 8 with
`row_active = [1]*6 + [0,0]`, reads rows 0-5, and records `padded_batch: 8` so it
is not misread as a true width-6 measurement.

Known gap: localization reaches first-differing **stage** (attention vs MoE vs LM
head), not first-differing **kernel**. `docs/evaluation.md` metric level 3 asks
for kernel-level attribution; reaching it would require modifying
`megakernel.cuh` to dump intermediates.

---

## 7. Verification status — read before trusting anything

**Neither file has ever been executed.** There is no Hopper GPU here, the host is
Windows, and local torch is CPU-only.

| Check | Status |
|---|---|
| `bash -n` on the shell script | done |
| `python -m py_compile` on the Python | done |
| Line-by-line re-read of every upstream call, shape and constant | done |
| Execution of either file | **never** |
| Any GPU measurement | **never** |

The file header ranks what is most likely to need adjustment on first contact
with hardware:

1. **VRAM.** `make_fast_nmc_weights` allocates roughly 64 GiB of synthetic bf16
   weights (`W_moe_upgate` alone is 6272×1536×2048 bf16, ~39 GiB), and the KV
   arena then takes `FRAC_VRAM_UTILIZATION` of what remains. **On an 80 GiB H100
   this is tight. Do not book a 40 GiB card.** If allocation fails, lower
   `--prompt-len` or `FRAC_VRAM_UTILIZATION`.
2. **Private-API coupling.** Six underscore-prefixed upstream functions are used.
   Signatures were read at `67d0b9ca` and are asserted at startup, so a different
   commit fails loudly rather than silently — but pin that commit.
3. **Sliding-window page-table expectation.** The exact eviction boundary lives
   in C++ (`src/kv/cache.cpp`); the Python side predicts
   `max(0, seqlen - sliding_window + 1)`. If the "unallocated page inside the live
   window" assertion fires on a geometry you believe correct, re-derive that
   prediction — not the fill. (`NmcConfig.release()` sets `sliding_window=4096`
   with `layer_types` alternating full/sliding attention.)
4. **Wall-clock.** The first launch at each batch width JIT-compiles a kernel, and
   the fill plus fingerprint walk 49 layers per row in Python.
5. **`build_attn_drain_queue` with masked rows** carrying position 0 at width 8
   (the k=5 padded arm). Upstream's own runner does exactly this, so it should be
   fine — but this is the one path with **no local evidence at all**.

---

## 8. Environment facts established this session

| Fact | Value |
|---|---|
| GPU | RTX 5060 Laptop, sm_120, 8151 MiB, driver 592.25, CUDA 13.1 |
| Local torch | `2.15.0+cpu` — **CPU-only**, `torch.cuda.is_available()` is False |
| Newest CUDA torch wheel available | `2.14.1+cu130` (a slight downgrade; still satisfies the `torch>=2.4` pin) |
| Triton | 3.8.0 installed |
| nvcc | 13.1, V13.1.115, on the Windows host |
| WSL2 | Ubuntu, running — gives the Linux environment upstream requires |
| Python | miniconda base, 3.13, `C:\Users\nak00\miniconda3` |
| Not installed in base | `pytest`, `transformers`, `mkparity`, `batch_invariant_ops` |
| Cohere repo | commit `67d0b9ca…`, Apache-2.0, submodules **uninitialized** (`ext/` empty) |
| Cohere upstream test suites | `src/tests/` — `test_kv_bindings.py`, `test_decode_layers.py` (needs GPU + checkpoint), `test_token_callback.py` (no CUDA), `test_binding_invariants.py` (helper) |

**Open decision, never resolved:** installing a CUDA torch would land in the
miniconda **base** env, shared with other CSE 597 coursework. A dedicated venv is
the safe alternative (~3 GB re-download). This blocks running
`harness/parity_hf.py` on the 5060, which is the one real GPU measurement
available locally.

**Checkpoint:** the proprietary North Mini Code checkpoint is **not** available.
It is not needed — `runner.py --fast` without `--real-weight` uses baked-in
geometry, and determinism questions do not require real weights. Only
fidelity/KL comparisons and `test_decode_layers.py` need it.

---

## 9. Discovery: the `origin/gpu-runbook` branch

`main` is not the most developed branch. `origin/gpu-runbook` carries ~2,400
lines that do not exist on `main`, including:

- `RUNBOOK.md` — ten GPU tasks (T1–T10) in dependency order with acceptance
  criteria, targeting ROAR Collab's A40 (sm_86, 84 SMs) and A100 40GB (sm_80, 108
  SMs), plus a Modal H100 for the Hazy runs.
- `CLAUDE.md` — agent rules: secrets handling, stop conditions, what to commit,
  work on branch `roar-runs`, never run GPU work on a login node.
- `experiments/mpk/`, `experiments/hazy/`, `experiments/margins/`
- `slurm/` — `setup.sh`, `submit.sh`, and nine `.sbatch` jobs
- `scripts/analyze.py`, `scripts/env_report.py`, `scripts/build_prompts.py`
- `src/mkparity/analysis.py`, `tests/test_analysis.py`, `tests/test_slurm.py`
- `prompts/eval64_ids.json`, `docs/run_log.md`

**This matters for scoping.** The project's designed path for real megakernel
measurement is MPK on ROAR's Ampere GPUs plus Hazy on a Modal H100. `plan.md` §6
assigns the RTX 5060 only "local development, reference runs and a timeboxed MPK
port." Cohere is listed in `plan.md` §3.3 as *related work* — it validated
accuracy by benchmark scores only — and is **not** one of the study's measurement
targets. If "run batch-invariance megakernel tests" came from an advisor or
teammate, `RUNBOOK.md` is very likely what was meant. Worth confirming before
spending on an H100.

The work in this report is complementary, not a substitute: it adds a Cohere arm
that the plan does not currently have.

---

## 10. Next steps

Ordered by cost.

1. **Confirm the ask.** Check whether the expected deliverable is the Cohere
   experiment in this report or `RUNBOOK.md` on ROAR. They are different projects.
2. **Resolve the torch decision** (§8) and run `harness/parity_hf.py` on the 5060
   with `--bi none` and `--bi tm`. About an hour, free, and it produces genuine
   sm_120 verify-vs-decode numbers — a data point the plan does not have.
   `--bi vllm` is unavailable (vLLM is Linux-only). Note that `batch_invariant_ops`
   covers `mm`/`addmm`/`log_softmax`/`mean.dim` but **not** attention, so
   attention divergence should persist, consistent with H2.
3. **Run `RUNBOOK.md` T1–T4 on ROAR.** Free, already scripted, and T4 is the
   project's go/no-go gate on MPK/Ampere.
4. **Acquire an 80 GiB H100**, run `build_cohere_h100.sh`, then
   `batch_invariance.py`. Expect to iterate on the five items in §7. Budget time
   for first-contact debugging; nothing here has been executed.
5. **Only if a Blackwell megakernel number is genuinely required:** the MPK
   sm_120 port (§4). Not Cohere.

---

## 11. Repository state and loose ends

- `main` is at `720d46f`, one commit ahead of `origin/main` (`23d0e6c`).
  **Not pushed.**
- Untracked, none of it gitignored:
  - `.notes-cohere/` — `cohere-api-notes.md` and `cohere-api-review.md`. These
    are the verified Cohere API findings (decode launch sequence, tensor shapes,
    the determinism hazard, the batch-width mapping), salvaged from an abandoned
    vendoring attempt and corrected across two review rounds. **Keep until the
    first successful H100 run**; they are the reference for `batch_invariance.py`.
    Their vendoring/packaging/licensing sections are obsolete — ignore those.
  - `.agents/` — this report.
  - `.worktrees/` — an empty leftover directory from a removed git worktree. The
    worktree is deregistered and its branch deleted; only the directory remains,
    held by an OneDrive file lock. Inert; delete when the lock clears.
- The Cohere source repo at `…\final\cohere-megakernel` was treated as read-only
  throughout and is **unmodified**, with its submodules still uninitialized.
- Three workflow runs were aborted during the session (a CPU-emulation port, a
  vendoring run, and a scope-trimmed continuation of it). Nothing from them
  landed on `main` except this report's `.notes-cohere/` salvage.

### Caveat on this document

Every file:line citation here was read from source during the session. Claims
attributed to `docs/plan.md` (notably MPK's sm_120 gate and the shared-memory
budget) are the project team's findings, repeated but **not** independently
verified. Statements about sm_120 hardware capability are supported by the linked
public sources. Statements about `batch_invariance.py`'s runtime behaviour are
**predictions**: the file has never run.

*Content in the linked external sources was paraphrased for compliance with
licensing restrictions.*
