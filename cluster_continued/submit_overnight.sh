#!/usr/bin/env bash
set -euo pipefail
: "${CONFIG:?Export CONFIG to the absolute config path}"
source "$CONFIG"
cd "$REPO"
if [[ -e "$OUT" || -e "$CONDA_ENV" || -e "$(dirname "$REPO")/inputs" ]]; then
  echo 'Run directory already has inputs, an environment, or outputs; refusing to submit duplicates.' >&2
  exit 1
fi
prep=$(sbatch --parsable --export=ALL --partition=batch --cpus-per-task=4 --mem=32G --time=08:00:00 cluster_continued/bootstrap.slurm)
printf 'Preparation: %s\n' "$prep"
base=$(CONDITION=intens_p sbatch --parsable --export=ALL --dependency="afterok:$prep" --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=128G --time=24:00:00 --constraint=a100 cluster_continued/train.slurm)
printf 'Original: %s\n' "$base"
rare=$(CONDITION=rarity sbatch --parsable --export=ALL --dependency="afterok:$prep" --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=128G --time=24:00:00 --constraint=a100 cluster_continued/train.slurm)
printf 'Rarity: %s\n' "$rare"
evaljob=$(sbatch --parsable --export=ALL --dependency="afterok:$base:$rare" --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=128G --time=04:00:00 --constraint=a100 cluster_continued/evaluate.slurm)
printf 'Evaluation: %s\n' "$evaljob"
printf '%s\n' "Preparation=$prep" "Original=$base" "Rarity=$rare" "Evaluation=$evaljob" | tee cluster_continued/submitted_jobs.txt
