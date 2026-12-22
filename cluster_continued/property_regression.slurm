#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=dreams-properties
set -euo pipefail

: "${DREAMS_RUN_ROOT:?Export the Tufts scratch project root before submission}"
: "${PROPERTY_RUN:?Export a new fine-tuning output directory before submission}"
repo="$DREAMS_RUN_ROOT/DreaMS_adaptive50k"
run_200k="$DREAMS_RUN_ROOT/experiment_scratch200k"
environment="${DREAMS_CONDA_ENV:-$DREAMS_RUN_ROOT/conda-eval-repair}"
architecture="$run_200k/runs/intens_p/last.ckpt"
manifest="$PROPERTY_RUN/manifest.npz"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
module load miniforge/25.3.0
eval "$(conda shell.bash hook)"
conda activate "$environment"

stage=${1:?Use prepare, smoke, or train}
if [[ "$stage" == prepare ]]; then
  dataset="$DREAMS_RUN_ROOT/inputs/MassSpecGym_MurckoHist_split.hdf5"
  digest=ccda2c4114d9b21413977df03376ca0fc097956a7fa304b861a3154a2b81e64f
  printf '%s  %s\n' "$digest" "$dataset" | sha256sum --check
  srun --ntasks=1 python -u cluster_continued/finetune_properties.py prepare "$dataset" "$manifest"
  exit
fi

run_arm() {
  local arm=$1 steps=$2 batch_size=$3 checkpoint
  local extra=()
  case "$arm" in
    intens_p|rarity)
      checkpoint="$run_200k/runs/$arm/last.ckpt"
      extra+=(--expected-step 200000)
      ;;
    published)
      checkpoint="$DREAMS_RUN_ROOT/inputs/ssl_model.ckpt"
      ;;
    *) echo "Unknown arm: $arm" >&2; return 1 ;;
  esac
  if [[ "$stage" == smoke ]]; then extra+=(--smoke); fi
  printf 'stage=%s arm=%s updates=%s batch_size=%s\n' "$stage" "$arm" "$steps" "$batch_size"
  srun --ntasks=1 python -u cluster_continued/finetune_properties.py train \
    "$manifest" "$architecture" "$checkpoint" "$PROPERTY_RUN/$stage/$arm" \
    --steps "$steps" --batch-size "$batch_size" "${extra[@]}"
}

case "$stage" in
  smoke)
    for arm in intens_p rarity published; do
      run_arm "$arm" 20 "${2:-16}"
    done
    ;;
  train)
    run_arm "${2:?Supply the arm}" "${3:?Supply the shared step budget}" "${4:-16}"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 1 ;;
esac
