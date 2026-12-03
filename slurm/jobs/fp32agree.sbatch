#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
# E5: per-token agreement with fp32 on each run's own prefix, for every run listed in
# MKP_AGREE_FILE (default experiments/margins/e5_runs.txt). Outputs that exist are skipped.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
status=0
while read -r name runs arm rep model sys; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  out="results/margins/$name.json"
  [[ -f "$out" ]] && { echo "=== $name: exists, skipped"; continue; }
  [[ -d "$runs" ]] || { echo "=== $name: missing runs, skipped"; status=1; continue; }
  sysarg=(); [[ "${sys:-}" == none ]] && sysarg=(--system "")
  echo "=== $name"
  python experiments/margins/fp32_agreement.py --runs "$runs" --arm "$arm" --rep "$rep" --model "$model" \
    "${sysarg[@]}" --out "$out" | tail -n 1 || status=1
done < "${MKP_AGREE_FILE:-experiments/margins/e5_runs.txt}"
exit $status
