#!/usr/bin/env bash
#SBATCH --job-name=dreams-cont
#SBATCH --nodes=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
: "${CONDITION:?Export CONDITION=intens_p, uniform, rarity, rarity_only, or error_weighted}"
if [[ -n ${CONDA_MODULE:-} ]]; then module load "$CONDA_MODULE"; fi
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
nvidia-smi
srun --ntasks="$GPUS" --ntasks-per-node="$GPUS" bash "$REPO/cluster_continued/run_worker.sh" "$CONDITION"
