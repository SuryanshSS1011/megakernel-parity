#!/usr/bin/env bash
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
# Locate the ns_B4 illegal memory access on Ampere. compute-sanitizer cannot finish a
# spin-waiting persistent kernel, so this compiles with -lineinfo, lets the driver write a
# GPU core dump on the exception, and reads the faulting kernel, PC and source line with
# cuda-gdb. Output goes to scratch; the results trees are not touched.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
out="$MKP_SCRATCH/b4_coredump/${SLURM_JOB_ID:-local}"
mkdir -p "$out"
export NVCC_APPEND_FLAGS="-lineinfo"
export CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION=0
export CUDA_COREDUMP_FILE="$out/core_%h_%p"
python experiments/mpk/run_mpk.py --mirage-root "$MIRAGE_ROOT" --model "${MKP_MODEL:-Qwen/Qwen3-0.6B}" \
  --profile smoke --arms "${MKP_ARMS:-ns_B4}" --limit 1 --out "$out/results" --timeout 900 || true
find "$out/results" -name "*.log" -exec tail -n 15 {} \;
core="$(ls -t "$out"/core_* 2>/dev/null | head -1)"
[[ -n "$core" ]] || { echo "no GPU core dump written"; exit 1; }
echo "=== core: $core"
cuda-gdb -batch -ex "target cudacore $core" -ex "info cuda kernels" -ex "info cuda lanes" \
  -ex "bt" -ex "info line *\$pc" -ex "x/4i \$pc" 2>&1 | tail -n 80
