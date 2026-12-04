#!/usr/bin/env bash
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
# Row invariance of the 3b0132d linear tasks (M2 localization): row 0's output bits at
# batch sizes 1..8, through experiments/mpk/row_invariance. Built with GCC 12 and
# MPK_TARGET_CC=80, as kernels_legacy.sbatch builds the standalone kernels.
#   MKP_OUT_SUFFIX   appended to the results file name
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
module load gcc/12.2.0 || exit 1
export CC=gcc CXX=g++
"$MKP_LEGACY_ENV/bin/python" experiments/mpk/row_invariance/row_invariance.py \
  --mirage-root "${MKP_ROWINV_ROOT:-$MIRAGE_LEGACY_ROOT}" \
  --build-dir "/scratch/sss6371/rowinv_build${MKP_OUT_SUFFIX:-}" \
  --out "results/mpk_kernels/rowinv-${MKP_ROWINV_TAG:-3b0132d}-${MKP_GPU_TAG}${MKP_OUT_SUFFIX:-}.json"
