#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
# T9: fp32 top-2 margin at each first divergence, for every comparison listed in
# MKP_PAIRS_FILE (default experiments/margins/t9_pairs.txt). The fp32 replay does not
# depend on the GPU that produced the runs, so this also runs without one (--gpu none).
# Comparisons whose output already exists are skipped.
source "${MKP_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
mkp_banner
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
status=0
while read -r name model ra aa pa rb ab pb sys; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  out="results/margins/$name.json"
  [[ -f "$out" ]] && { echo "=== $name: exists, skipped"; continue; }
  [[ -d "$ra" && -d "$rb" ]] || { echo "=== $name: missing runs, skipped"; status=1; continue; }
  sysarg=(); [[ "${sys:-}" == none ]] && sysarg=(--system "")
  echo "=== $name"
  python experiments/margins/margin_at_divergence.py --model "$model" --runs "$ra" --a "$aa" --rep "$pa" \
    --runs-b "$rb" --b "$ab" --rep-b "$pb" "${sysarg[@]}" --out "$out" | tail -n 1 || status=1
done < "${MKP_PAIRS_FILE:-experiments/margins/t9_pairs.txt}"
exit $status
