#!/usr/bin/env bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
# Check the Ampere fixes for ns_B4 and ns_splitkv. Optionally rebuilds mirage first
# (MKP_REBUILD=1, needed after a change under src/), then runs each arm in MKP_ARMS on
# the smoke prompt with GPU core dumps enabled, prints the first decoded tokens of every
# row, and reads the faulting PC and line from any core dump with cuda-gdb. Output goes to
# $MKP_SCRATCH/ampere_fix/<job>; the results trees are not touched.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
out="$MKP_SCRATCH/ampere_fix/${SLURM_JOB_ID:-local}"
mkdir -p "$out"
if [[ "${MKP_REBUILD:-0}" == 1 ]]; then
  export MAX_JOBS="${SLURM_CPUS_PER_TASK:-16}" CMAKE_BUILD_PARALLEL_LEVEL="${SLURM_CPUS_PER_TASK:-16}"
  (cd "$MIRAGE_ROOT" && python -m pip install -e . --no-build-isolation --no-deps >"$out/build.log" 2>&1) \
    || { tail -n 40 "$out/build.log"; echo "mirage rebuild failed"; exit 1; }
  echo "mirage rebuilt"
fi
export NVCC_APPEND_FLAGS="-lineinfo"
export CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION=0
model="${MKP_MODEL:-Qwen/Qwen3-0.6B}"
for arm in $(echo "${MKP_ARMS:-ns_B4:ns_splitkv}" | tr ":," "  "); do
  echo "=== arm $arm"
  export CUDA_COREDUMP_FILE="$out/core_${arm}_%p"
  python experiments/mpk/run_mpk.py --mirage-root "$MIRAGE_ROOT" --model "$model" \
    --profile smoke --arms "$arm" --limit 1 --out "$out/results" --timeout 900 || true
  find "$out/results" -path "*/$arm/*.log" -exec tail -n 6 {} \;
  find "$out/results" -path "*/$arm/*" -name "*__r0.json" | while read -r j; do
    python - "$j" "$model" <<"PY"
import json, sys
from transformers import AutoTokenizer
d = json.load(open(sys.argv[1]))
rows = d["all_token_ids"]
rows = json.loads(rows) if isinstance(rows, str) else rows
tok = AutoTokenizer.from_pretrained(sys.argv[2])
print("rc", d["returncode"], "rows", len(rows))
for i, r in enumerate(rows):
    print(f"row {i} ids {r[:12]}")
    print(f"row {i} text {tok.decode(r[:48])!r}")
PY
  done
  core="$(ls -t "$out"/core_"${arm}"_* 2>/dev/null | head -1 || true)"
  if [[ -n "$core" ]]; then
    echo "=== core: $core"
    cuda-gdb -batch -ex "target cudacore $core" -ex "info cuda kernels" \
      -ex "bt" -ex "info line *\$pc" -ex "x/4i \$pc" 2>&1 | grep -v "divergent" | tail -n 40
  fi
done
