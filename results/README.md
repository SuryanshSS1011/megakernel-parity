# Results

Every number in [docs/findings.md](../docs/findings.md) comes from a file here, and the [run log](https://github.com/SuryanshSS1011/megakernel-parity/blob/lab-notebook/docs/run_log.md) on the lab-notebook branch gives the job that wrote it. Nothing has been deleted or overwritten: smoke runs and runs later found invalid are kept and labelled below.

Run records follow `<gpu>/<model>/<arm>/<prompt>__r<rep>.json` (schema `mkparity.run.v1`: token ids, per-step logit hashes, top-2 margins, timing). `scripts/analyze.py` writes the `summary_*.json` / `.md` files at this level.

`scripts/overheads.py` writes `overheads.csv` and `overheads.md` at this level: the latency cost of every fix in the findings, recomputed from the run records with prompt-level bootstrap intervals, plus the per-arm medians, MPK kernel build times and what was not measured.

## By system

| Directory | System and build | GPUs | What it holds | Findings |
|---|---|---|---|---|
| `hazy/` | Hazy low-latency Llama, 7309cec | H100 | Run-to-run repeats (`e3_*`) and single-step relaunch diagnostics (`diag_*.json`), stock and each fix variant | 3 |
| `mpk_3b0132d/` | MPK at 3b0132d | A40, A100, H100 | Speculative vs plain decoding, never-accept control, row-invariant verify with and without lowest-index ties, cross-GPU plain decoding | 4, 5 |
| `mpk/` | MPK at ed771bd, before the lm_head fix | A40, A100, H100 | Plain decode, repeats, cross-GPU, Hopper variants | 3, 5 |
| `mpk_lmfix/` | MPK at ed771bd with the Ampere fixes | A40, A100 | Repeats, split-KV and tile variants, batch of 4, Qwen3-8B (A100) | 3, 4, 5 |
| `mpk_lmfix_rows/` | derived from `mpk_lmfix/` | A40, A100 | Each row of the multi-request runs as its own arm (`scripts/split_batch_rows.py`) | 4 |
| `mpk_kernels/` | MPK kernels | A40, A100 | Row-invariance harness (`rowinv-*`); standalone kernel checks | 4 |
| `cohere/` | Cohere megakernel, 67d0b9c, North Mini Code | H100 | Stock, split-K-1 and fixed-tiling runs at batch 1 and 8, prefill-path verify, expert routing (`router__*`), speculative decoding verified inside the megakernel (`spec_*`), the same at four sampling temperatures (`spec_*_T*`), cross-batch dependence (`xbatch_*`) | 7 |
| `hf_parity/` | Hugging Face Transformers | A40 | Verify(k+1) vs decode(1), bf16 and fp32 | 4 |
| `margins/` | all | | fp32 top-2 margin at every first divergence (`<build>__<gpu>__<model>__<a>_vs_<b>.json`) and per-token agreement with an fp32 model (`fp32agree__*`) | 2 to 5 |
| `emulator/` | CPU reduction-schedule emulator | CPU | The study that motivated the GPU work (Nov 21) | |
| `env/` | | A40 | Environment reports for the MPK builds | |

## Smoke and invalid runs, kept for the record

| Path | Why it is not used |
|---|---|
| `mpk_smoke/`, `mpk_3b0132d_smoke/`, `h3_smoke/` | Short smoke profiles (2 prompts, 64 tokens) that checked each arm before its full run |
| `mpk_kernels/A40*.json`, `mpk_kernels/A100-PCIE-40GB.json` | ed771bd standalone kernel checks: every check errored or ran in mirage's test mode, which is broken at ed771bd (findings section 8) |
| `mpk_kernels/A100-PCIE-40GB-3b0132d*.json` | The 3b0132d standalone extend wrapper returns values off by up to 1e38 in upstream's own test as well (findings section 4) |
| `torch` arms under `hazy/` | Reused megakernel KV state, so not a valid baseline |
| `cohere/*/spec_stock_k03_l1_n48_T0-1_pr2`, `cohere/*/xbatch_split1-fixed_bs2_p1_s2_n16` | Smoke runs (1 prompt or probe) that checked the temperature and cross-batch drivers before their full runs |

## Names in paths

Directory and arm names are the short codes the runners used; they map to the names in the findings as follows.

| In paths | Meaning |
|---|---|
| `ns`, `spec_k<k>` | plain decoding; prompt-lookup speculative decoding with draft length k |
| `*_nacc` | never-accept control: every draft rejected |
| `*_m2`, `*_m2am` | row-invariant verify; row-invariant verify with lowest-index argmax ties (`ns_am`: plain decoding with that tie rule) |
| `*_nt` | norm_linear with no tail atom |
| `ns_rep`, `r<n>` | repeats of the same run |
| `ns_splitkv`, `ns_T16`, `ns_B4` | split-KV attention, the 32×64 attention tile, a batch of 4 identical requests |
| Hazy `m1`, `rf`, `m1rf`, `fa`, `farf` | fixed-order fp32 combine; release/acquire fences; both; fp32 combine in arrival order; with fences |
| Cohere `stock`, `split1`, `bs8` | stock tiling; split-K 1 for O-proj and router; batch of 8 |
| `e3_*`, `fp32agree__*` | Hazy run-to-run repeats; fp32 agreement |
