#!/usr/bin/env bash
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1
# Dry-run the resume of every full-run job that runs on this GPU type, so the launches it
# would add can be checked before the real resume. Results paths include the GPU name,
# so this needs a GPU of the target type. It runs nothing on the GPU itself.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
plan() { echo "=== $1"; shift; python experiments/mpk/run_mpk.py "$@" --retry-failed --dry-run | tail -n 40; }
legacy=(--mirage-root "$MIRAGE_LEGACY_ROOT" --python "$MKP_LEGACY_ENV/bin/python" --profile full
        --out "$MKP_REPO/results/mpk_3b0132d")
case "$MKP_GPU_TAG" in
  A40)
    plan "T7 ed771bd" --mirage-root "$MIRAGE_ROOT" --model Qwen/Qwen3-1.7B --profile full \
      --arms ns:ns_nocache:ns_rep:torch
    for m in Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B; do
      plan "legacy 3b0132d $m" "${legacy[@]}" --model "$m" --arms ns:ns_rep
    done ;;
  A100*)
    for m in Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B; do
      plan "E1 3b0132d $m" "${legacy[@]}" --model "$m" --arms ns:ns_rep:spec_k3:spec_k5
    done
    plan "T8 ed771bd" --mirage-root "$MIRAGE_ROOT" --model Qwen/Qwen3-1.7B --profile cross --arms ns:ns_rep ;;
  *) echo "no plan for $MKP_GPU_TAG"; exit 1 ;;
esac
