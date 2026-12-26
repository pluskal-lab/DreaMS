#!/usr/bin/env bash
#SBATCH --job-name=dreams-eval
#SBATCH --nodes=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
if [[ -n ${CONDA_MODULE:-} ]]; then module load "$CONDA_MODULE"; fi
eval "$(conda shell.bash hook)"
conda activate "${DREAMS_CONDA_ENV:-$CONDA_ENV}"
if [[ -n ${EVAL_CONDITION:-} ]]; then
  srun --ntasks=1 bash "$REPO/cluster_continued/run_worker.sh" eval "$EVAL_CONDITION"
  exit
fi
for name in initial intens_p rarity; do
  srun --ntasks=1 bash "$REPO/cluster_continued/run_worker.sh" eval "$name"
done
if [[ -f "$OUT/runs/uniform/last.ckpt" ]]; then
  srun --ntasks=1 bash "$REPO/cluster_continued/run_worker.sh" eval uniform
else
  echo 'Optional uniform checkpoint not present; skipping.'
fi
