#!/usr/bin/env bash
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
# E1, verify vs decode, on the mirage build at MIRAGE_LEGACY_COMMIT, where prompt-lookup
# spec decode still runs end to end. ed771bd cannot run it (see docs/run_log.md).
#   MKP_E1_PROFILE=smoke|full|cross   prompt count and token count, from run_mpk.py
#   MKP_E1_ARMS                       arms, space-separated (sbatch --export splits on commas);
#                                     spec arms need ns as their reference
#   MKP_E1_MODELS                     models, space-separated
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
# The 3b0132d demo JIT-compiles against the headers under MIRAGE_ROOT and MIRAGE_HOME,
# which common.sh points at the ed771bd checkout.
export MIRAGE_ROOT="$MIRAGE_LEGACY_ROOT" MIRAGE_HOME="$MIRAGE_LEGACY_ROOT"
profile="${MKP_E1_PROFILE:-smoke}"
arms="${MKP_E1_ARMS:-ns spec_k3 spec_k5}"
# Smoke and full runs keep separate trees, so a smoke record is never taken as a full one.
root="$MKP_REPO/results/mpk_3b0132d"
[[ "$profile" == smoke ]] && root+="_smoke"
status=0
for model in ${MKP_E1_MODELS:-Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B}; do
  python experiments/mpk/run_mpk.py --mirage-root "$MIRAGE_LEGACY_ROOT" \
    --python "$MKP_LEGACY_ENV/bin/python" --model "$model" --profile "$profile" \
    --arms "${arms// /,}" --out "$root" \
    --timeout "${MKP_E1_TIMEOUT:-900}" --retry-failed ${MKP_RUN_ARGS:-} || status=1
done
python scripts/analyze.py "$root" --out "results/summary_e1_${profile}_${MKP_GPU_TAG}" || status=1
exit $status
