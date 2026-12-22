#!/usr/bin/env bash
#SBATCH --job-name=dreams-embeddings
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
if [[ -n ${CONDA_MODULE:-} ]]; then module load "$CONDA_MODULE"; fi
eval "$(conda shell.bash hook)"
conda activate "${DREAMS_CONDA_ENV:-$CONDA_ENV}"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

followup="$OUT/followup_50k"
manifest="$followup/pairs.npz"
stage=${1:?Use prepare or score}
shift
case "$stage" in
  prepare)
    dataset="$DREAMS_RUN_ROOT/inputs/MassSpecGym_MurckoHist_split.hdf5"
    digest=ccda2c4114d9b21413977df03376ca0fc097956a7fa304b861a3154a2b81e64f
    if [[ ! -e "$dataset" ]]; then
      downloaded=$(mktemp "$dataset.part.XXXXXX")
      trap 'rm -f "$downloaded"' EXIT
      curl --fail --location --retry 3 --output "$downloaded" \
        'https://huggingface.co/datasets/roman-bushuiev/GeMS/resolve/main/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5'
      printf '%s  %s\n' "$digest" "$downloaded" | sha256sum --check --status
      mv "$downloaded" "$dataset"
    fi
    printf '%s  %s\n' "$digest" "$dataset" | sha256sum --check
    printf '%s  %s\n' "$digest" "$dataset" > "$followup/dataset-sha256.txt"
    python cluster_continued/benchmark_embeddings.py prepare "$dataset" "$manifest"
    sha256sum "$manifest" > "$followup/pairs-sha256.txt"
    ;;
  score)
    group=${1:?Name the output group}
    shift
    pairs_dir=${EMBED_PAIRS_DIR:-$followup}
    results_dir=${EMBED_RESULTS_DIR:-$followup}
    sha256sum --check "$pairs_dir/pairs-sha256.txt"
    srun --ntasks=1 python cluster_continued/benchmark_embeddings.py score \
      "$pairs_dir/pairs.npz" "$OUT/runs" "$results_dir/embeddings_$group.json" \
      --expected-step "${EVAL_EXPECTED_STEP:-50000}" "$@"
    ;;
  *)
    echo "Unknown embedding job stage: $stage" >&2
    exit 1
    ;;
esac
