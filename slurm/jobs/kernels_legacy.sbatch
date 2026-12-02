#!/usr/bin/env bash
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
# E2 on mirage 3b0132d: verify attention against decode attention as standalone kernels.
# Builds MPK's tests/runtime_python extension into scratch once, then runs the check.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
export MIRAGE_ROOT="$MIRAGE_LEGACY_ROOT" MIRAGE_HOME="$MIRAGE_LEGACY_ROOT"
py="$MKP_LEGACY_ENV/bin/python"
# torch extensions need GCC 9 or newer (RHEL 8 ships 8), and this commit's setup.py does not
# define the backend. The module stays loaded so the extension finds GCC 12's libstdc++.
module load gcc/12.2.0 || exit 1
export CC=gcc CXX=g++ NVCC_APPEND_FLAGS="-DMIRAGE_BACKEND_USE_CUDA -DMPK_TARGET_CC=80"
lib="$MKP_SCRATCH/runtime_kernel_3b0132d"
if ! compgen -G "$lib/runtime_kernel*.so" >/dev/null; then
  export MAX_JOBS="${SLURM_CPUS_PER_TASK:-16}"
  (cd "$MIRAGE_LEGACY_ROOT/tests/runtime_python" &&
     "$py" setup.py build_ext --build-lib "$lib" --build-temp "$lib/build") || exit 1
fi
# Upstream's own standalone tests, for reference (they print pass or fail and never assert).
for t in test_decoding_w_norm.py test_extend_w_norm.py; do
  echo "=== upstream $t"
  (cd "$MIRAGE_LEGACY_ROOT/tests/runtime_python" && PYTHONPATH="$lib" "$py" "$t" 2>&1 |
     grep -E "Testing|Max diff|passed|failed|Error" | tail -n 40) || echo "(upstream $t exited non-zero or printed no result lines)"
done
# MKP_SANITIZE=1 runs the check under compute-sanitizer memcheck; these are ordinary
# kernel launches, not a persistent kernel, so memcheck finishes.
pre=(); [[ "${MKP_SANITIZE:-0}" == 1 ]] && pre=(compute-sanitizer --tool memcheck --print-limit 20)
PYTHONPATH="$lib" "${pre[@]}" "$py" experiments/mpk/kernel_parity_legacy.py \
  --out "results/mpk_kernels/${MKP_GPU_TAG}-3b0132d${MKP_OUT_SUFFIX:-}.json" ${MKP_RUN_ARGS:-}
