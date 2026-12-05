# Timeline

The project in twelve days, from the first commit to the last measurement. Each milestone has a git tag that shows the research at that point. The history on `main` is curated: the same work, regrouped into one commit per topic and dated by when it was done. Every commit as it was originally made, including the cluster runbook, Slurm jobs and agent rules that ran the experiments, is on the [`lab-notebook`](../../../tree/lab-notebook) branch, with the same milestones tagged `lab/<date>-<name>`. [run_log.md](run_log.md) is the full lab notebook behind every line here; the commits per day below are counted on `lab-notebook`.

![Commits per day and milestones](figures/timeline.png)

| Date | Tag | What happened |
|---|---|---|
| Nov 21 | | CPU emulator of megakernel reduction schedules on a char-level TinyLlama: summation order alone flips greedy tokens, and fp32 accumulation removes the flips ([results/emulator](../results/emulator)). |
| Nov 24 | [`2026-11-24-scaffold`](../../../tree/2026-11-24-scaffold) | Repository scaffold: emulator, parity harnesses, the study plan with its four hypotheses and evaluation protocol (both in the repository at this tag). |
| Nov 26 | [`2026-11-26-runbook`](../../../tree/2026-11-26-runbook) | A plan of ten GPU tasks (the runbook, kept on `lab-notebook`), MPK and Hazy runners, Slurm jobs for ROAR Collab's A40 and A100, Modal for the H100. |
| Nov 29 | [`2026-11-29-first-gpu-runs`](../../../tree/2026-11-29-first-gpu-runs) | First GPU day, 25 commits: MPK builds and runs on Ampere, Hugging Face baselines, MPK spec decode patched to build on Ampere; prompt-lookup spec decode only works at the older build 3b0132d, so a second build is added for the verify-vs-decode study. |
| Nov 30 | [`2026-11-30-spec-vs-plain`](../../../tree/2026-11-30-spec-vs-plain) | Full speculative-vs-plain decoding comparison (64 prompts) and cross-GPU runs; the MPK study is moved to an H100 on Modal. |
| Dec 1 | [`2026-12-01-ampere-fixes`](../../../tree/2026-12-01-ampere-fixes) | fp32 margins at each divergence separate near-ties from faults, which exposes four MPK Ampere bugs, including the lm_head out-of-bounds store behind the A100's nondeterminism. Hopper and Hazy full runs. |
| Dec 2 | [`2026-12-02-findings-draft`](../../../tree/2026-12-02-findings-draft) | The four Ampere bugs filed upstream with one fix PR each (#848 to #855). Post-fix reruns: MPK on Ampere is bitwise deterministic. First findings draft. |
| Dec 3 | [`2026-12-03-mitigations`](../../../tree/2026-12-03-mitigations) | Row-invariant verify and the row-invariance check; the Hazy race fix (fixed-order combine plus fences) makes Hazy deterministic; the fp32 agreement study of precision; Qwen3-8B. |
| Dec 4 | [`2026-12-04-exact-parity`](../../../tree/2026-12-04-exact-parity) | Lowest-index argmax ties close the last gap: MPK spec decode is token-identical to plain decode at k = 1, 3, 5. Abstract. The argmax tie rule (#858), the short-sequence decode bug (#859) and the Hazy nondeterminism (Hazy #18) filed upstream ([upstream.md](upstream.md)). |
| Dec 5 | [`2026-12-05-cohere`](../../../tree/2026-12-05-cohere) | A third system: a code audit of Cohere's megakernel predicts its nondeterminism, H100 runs confirm it, and a one-line tiling change fixes it; the argmax fix is filed as a PR with a test (#861). |
