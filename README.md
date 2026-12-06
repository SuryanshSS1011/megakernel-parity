# megakernel-parity

[![tests](https://github.com/SuryanshSS1011/megakernel-parity/actions/workflows/tests.yml/badge.svg)](https://github.com/SuryanshSS1011/megakernel-parity/actions/workflows/tests.yml)

**Where bitwise reproducibility and verify/decode agreement break in LLM megakernels, why, and what restoring them costs.**

Megakernels run a whole LLM forward pass as one persistent GPU kernel. That makes decoding fast, but it gives up guarantees layer-by-layer inference gets almost for free: the same input giving the same output on every run, and speculative decoding's verify step producing exactly the tokens plain decoding would. This repository measures both in three open megakernels (Hazy's low-latency Llama megakernel, Mirage's MPK and Cohere's decode megakernel) on A40, A100 and H100 GPUs, and in Cohere's also whether one request's output depends on the rest of its batch. Every mismatch is traced to a kernel and every fix is costed.

**[Read the findings](docs/findings.md)** for the method, causes and caveats behind each number.

## Results

| Question | Answer |
|---|---|
| Is Hazy deterministic? | No: 20 launches, 20 distinct logit streams per prompt. A fixed-order fp32 combine **and** release/acquire fences give 32/32 bit-identical runs, at +9% latency |
| Is MPK deterministic? | Yes on Ampere, once an lm_head out-of-bounds store is fixed. The pinned build on the H100 still varies on near-ties |
| Does MPK's speculative decoding match plain decoding? | On 0 to 3% of generations. Row-by-row verify attention plus lowest-id argmax ties makes it 64/64 identical at k = 1, 3, 5, at +5 to 7% (k = 1) and +33 to 45% (k = 3) |
| Is Cohere's megakernel deterministic? | No: two GEMMs, one of them the MoE router, add bf16 partials in arrival order. Split-K 1 fixes it at +12.5%; verifying drafts inside the megakernel with a batch-independent tiling makes speculative decoding bitwise identical to plain decoding |
| Can a batch leak one request's data to another? | Its length, not its content: a request's logits change whenever another request pushes the batch past 1K tokens (0/96 identical), never with other requests' tokens (192/192). The batch-independent tiling closes it |
| Does sampling temperature make it worse? | No: stock reruns give the same text on 8 to 10 of 32 prompts at every temperature from 0 to 1 |
| Do precision and order matter equally? | No: order decides determinism, precision decides fidelity |
| What else turned up? | Eight MPK bugs, six filed upstream with five fixes, and the Hazy bug filed ([section 6](docs/findings.md#6-bugs-found-and-what-was-reported-upstream)) |

<p align="center"><img src="docs/figures/margins.png" width="900" alt="fp32 top-2 margin at the first differing token: rounding divergences sit below one logit, bugs at several logits"></p>

Every divergence is classified by the fp32 top-2 logit margin at the first differing token. Rounding lands on a near-tie (about 0.1 logits); a bug shows up at several logits. That is how the MPK bugs were found among thousands of ordinary rounding flips.

## Systems studied

| System | Builds | GPUs | Models |
|---|---|---|---|
| [MPK](https://github.com/mirage-project/mirage) | 3b0132d (speculative decoding), ed771bd (pinned) | A40, A100, H100 | Qwen3-0.6B, 1.7B, 8B |
| [Hazy Megakernels](https://github.com/HazyResearch/Megakernels), low-latency Llama | 7309cec | H100 | Llama-3.2-1B-Instruct |
| [Cohere megakernel](https://github.com/cohere-ai/cohere-megakernel) | 67d0b9c | H100 | North Mini Code 1.0 (30B MoE) |
| Hugging Face Transformers (baseline) | stock | A40, CPU | Llama-3.2-1B, Qwen3-1.7B |

## Repository

| Path | Contents |
|---|---|
| `docs/findings.md` | The full account |
| `experiments/{mpk,hazy,cohere}/` | Per-system runners, patches and Modal apps; each app's docstring lists its runs. Cohere's synthetic-weight batch-invariance harness is contributed by 23silicon |
| `experiments/margins/`, `experiments/emulator/` | Margin classification and fp32 agreement; the CPU reduction-order emulator |
| `src/mkparity/`, `harness/` | Comparison helpers and models; Hugging Face and vLLM verify-vs-decode harnesses |
| `results/` | Every run record ([map](results/README.md)) |
| `scripts/`, `tests/` | Prompt set, summaries and figures; the CPU test suite |

## Reproducing

```bash
pip install -e ".[dev]" && pytest -q
python scripts/build_prompts.py                                        # the 64-prompt set, hash-checked
uv run --no-project --with matplotlib python scripts/make_figures.py   # figures from results/
modal run experiments/cohere/modal_app.py::download                    # then any run listed in the app
```

GPU runs used ROAR Collab's A40 and A100 nodes through Slurm and an H100 on [Modal](https://modal.com). `main` is curated by topic; every original commit, the Slurm jobs and the [run log](https://github.com/SuryanshSS1011/megakernel-parity/blob/lab-notebook/docs/run_log.md) with each job's outcome and cost are on the [`lab-notebook`](../../tree/lab-notebook) branch.
