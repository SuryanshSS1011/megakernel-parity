#!/usr/bin/env bash
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
# Diagnostic for T5: run MPK's own test-mode tests on this GPU, then the harness's
# linear check under compute-sanitizer, to tell a harness bug from a test-mode
# fault on this architecture.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
set +e
tests="$MIRAGE_ROOT/tests/runtime_python/test_mode"
work="$(mktemp -d -p "$MKP_SCRATCH" mpk-selftest.XXXXXX)"
cd "$work"
for t in test_rmsnorm_testmode.py test_grid_dim_sweep_testmode.py test_qwen3_mlp_testmode.py \
         test_windowed_attention_testmode.py; do
  echo "=== upstream $t"
  timeout 900 python "$tests/$t" 2>&1 | tail -n 25
  echo "=== rc=${PIPESTATUS[0]} $t"
done
cd "$MKP_REPO"
echo "=== compute-sanitizer: kernel_parity --only linear"
CUDA_LAUNCH_BLOCKING=1 timeout 1500 compute-sanitizer --tool memcheck --print-limit 10 \
  python experiments/mpk/kernel_parity.py --only linear \
  --out "results/mpk_kernels/${MKP_GPU_TAG}-sanitizer-linear.json" 2>&1 | grep -vE "^\s*$" | tail -n 80
echo "=== rc=${PIPESTATUS[0]} sanitizer"
rm -rf "$work"
