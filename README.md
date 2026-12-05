# megakernel-parity

[![tests](https://github.com/SuryanshSS1011/megakernel-parity/actions/workflows/tests.yml/badge.svg)](https://github.com/SuryanshSS1011/megakernel-parity/actions/workflows/tests.yml)

**Where bitwise reproducibility and verify/decode agreement break in LLM megakernels, why, and what restoring them costs.**

Megakernels run a whole LLM forward pass as one persistent GPU kernel. That makes decoding fast, but it gives up two guarantees layer-by-layer inference gets almost for free: the same input giving the same output on every run, and speculative decoding's verify step producing exactly the tokens plain decoding would. This repository measures both in three open megakernels (the Hazy low-latency Llama megakernel, Mirage's MPK and Cohere's decode megakernel) on A40, A100 and H100 GPUs, traces every mismatch to a kernel, and tests fixes.

Start with the [abstract](docs/abstract.md), then the [findings](docs/findings.md).

## Results

| Question | Result |
|---|---|
| Is Hazy deterministic? | No: 20 launches give 20 distinct logit streams on every prompt. A fixed-order fp32 combine **and** release/acquire fences are both needed; together they give 32/32 bit-identical runs at +9% latency |
| Is MPK deterministic? | Yes on Ampere, once an lm_head out-of-bounds store is fixed (it caused the A100's nondeterminism). The pinned build on the H100 still varies on near-ties, cause not identified |
| Does MPK's speculative decoding match its plain decoding? | Only on 0 to 3% of 512-token generations. Running verify attention as decode attention, row by row, and sending argmax ties to the lowest token id makes it 64/64 identical at k = 1, 3 and 5, at +5 to 7% (k = 1) and +33 to 45% (k = 3) |
| Is Cohere's megakernel deterministic? | No: two GEMMs add four bf16 partials in arrival order, one of them the MoE router. A one-line tiling change (split-K 1) makes it bitwise deterministic at +12.5% and makes batch rows identical. Verifying drafts inside the megakernel, with a batch-independent tiling, makes speculative decoding bitwise identical to plain decoding at k = 1, 3 and 7 |
| Do precision and order matter equally? | No: order decides determinism, precision decides fidelity. An fp32 combine cuts disagreement with an fp32 model from 1.26% to about 0.75% of tokens, whatever the order |
| What else turned up? | Eight MPK bugs, six filed upstream (five with fixes), and the arrival-order bug filed with Hazy ([upstream contributions](docs/upstream.md)) |

<p align="center"><img src="docs/figures/margins.png" width="900" alt="fp32 top-2 margin at the first differing token: rounding divergences sit below one logit, bugs at several logits"></p>

Every divergence is classified by the fp32 top-2 logit margin at the first differing token. Rounding puts it on a near-tie (about 0.1 logits); a bug shows up at several logits. That is how the MPK bugs were found among thousands of ordinary rounding flips.

<p align="center"><img src="docs/figures/determinism.png" width="820" alt="Share of relaunches with identical per-step logits, Hazy and Cohere, before and after the fixes"></p>

<p align="center"><img src="docs/figures/parity_cost.png" width="820" alt="Exact match with plain decoding against ms per token for MPK speculative decoding and the parity fixes"></p>

## Documents

| | |
|---|---|
| [Abstract](docs/abstract.md) | One page, with the key numbers |
| [Findings](docs/findings.md) | The full account: questions, method, results for each system, bugs, caveats |
| [Cohere audit](docs/cohere_audit.md) | Every reduction in Cohere's decode kernel, and the prediction the runs confirmed |
| [Upstream contributions](docs/upstream.md) | Issues and pull requests filed with Mirage and Hazy |
| [Timeline](docs/timeline.md) | The project day by day, with a git tag for each milestone |
| [Run log](docs/run_log.md) | The lab notebook: every GPU job, its outcome and any fix it needed |
| [Results map](results/README.md) | What each results directory holds and which finding it backs |

## Systems studied

| System | Builds | GPUs | Models |
|---|---|---|---|
| [MPK](https://github.com/mirage-project/mirage) (Mirage persistent kernel) | 3b0132d (speculative decoding), ed771bd (pinned) | A40, A100, H100 | Qwen3-0.6B, 1.7B, 8B |
| [Hazy Megakernels](https://github.com/HazyResearch/Megakernels), low-latency Llama | 7309cec | H100 | Llama-3.2-1B-Instruct |
| [Cohere megakernel](https://github.com/cohere-ai/cohere-megakernel) | 67d0b9c | H100 | North Mini Code 1.0 (30B MoE) |
| Hugging Face Transformers (baseline) | stock | A40, CPU | Llama-3.2-1B, Qwen3-1.7B |

## Repository

| Path | Contents |
|---|---|
| `src/mkparity/` | Bitwise comparison helpers, run analysis, a TinyLlama model and the reduction-schedule emulator |
| `harness/` | Verify-vs-decode harnesses for Hugging Face and vLLM |
| `experiments/mpk/` | MPK sweep runner, row-invariance check, kernel checks, Modal app, and the patches (Ampere fixes, Hopper codegen fixes, opt-in parity ablations) |
| `experiments/hazy/` | Hazy run-to-run and relaunch scripts, the fix patches and the Modal app |
| `experiments/cohere/` | Real-weight driver, expert-routing comparison, speculative decoding verified inside the megakernel, Modal app; a synthetic-weight batch-invariance harness contributed by 23silicon (not yet run) |
| `experiments/margins/` | Margin classification and fp32 agreement |
| `experiments/emulator/` | CPU emulator study and roofline cost model |
| `scripts/` | Prompt set builder, results summarizer, per-row splitter, environment report, figure builder |
| `results/` | Every run record and summary ([map](results/README.md)) |
| `tests/` | CPU test suite |

## Reproducing

```bash
pip install -e ".[dev]"
pytest -q                                   # CPU test suite
python scripts/build_prompts.py             # the 64-prompt evaluation set, from public sources
uv run --no-project --with matplotlib python scripts/make_figures.py   # figures from results/
```

The GPU runs used ROAR Collab's A40 and A100 nodes through Slurm and an H100 on [Modal](https://modal.com). The Modal apps run as they are:

```bash
modal run experiments/hazy/modal_app.py --limit 32 --reps 20 --ntok 256       # Hazy run-to-run
modal run experiments/mpk/modal_mpk.py --build 3b0132d --profile full         # MPK on the H100
modal run experiments/cohere/modal_app.py::download                          # Cohere weights (CPU)
modal run experiments/cohere/modal_app.py::main --limit 32 --reps 5 --ntok 256 --verify
modal run experiments/cohere/modal_app.py::spec --limit 32 --ntok 256 --variants fixed,split1
```

The history on `main` is curated by topic. Every commit as originally made, including the Slurm jobs and the runbook that drove the cluster runs, is on the [`lab-notebook`](../../tree/lab-notebook) branch.
