#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
unset DREAMS_SCRATCH_OUT
source "$script_dir/scratch_50k_config.sh"
export CONFIG="$OUT/provenance/config.sh"
source "$CONFIG"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || "$TRAIN_INIT" != scratch || "$MAX_STEPS" != 50000 ]]; then
  echo 'Use the original Tufts scratch checkout and its saved 50,000-step configuration.' >&2
  exit 1
fi
cd "$REPO"

for arm in intens_p rarity rarity_only error_weighted; do
  [[ -r "$OUT/runs/$arm/last.ckpt" ]] || { echo "Missing $arm checkpoint" >&2; exit 1; }
done
followup="$OUT/followup_50k"
mkdir -p "$followup/logs"
lock="$followup/.submitting"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
jobs="$followup/jobs.tsv"
if [[ ! -e "$jobs" ]]; then
  printf 'stage\tjob_id\n' > "$jobs"
fi

submit() {
  local stage=$1 job
  shift
  job=$(awk -v stage="$stage" '$1 == stage {print $2}' "$jobs")
  if [[ -z "$job" ]]; then
    job=$("$@") || return 1
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm reply for $stage: $job" >&2; return 1; }
    printf '%s\t%s\n' "$stage" "$job" >> "$jobs"
  fi
  printf '%s\t%s\n' "$stage" "$job" >&2
  printf '%s\n' "$job"
}

gpu=(--parsable --export=ALL --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --constraint=a100)
uniform=$(submit train_uniform env CONDITION=uniform RESUME=0 sbatch "${gpu[@]}" \
  --mem=128G --time=04:00:00 --job-name=dreams-s50-uniform \
  --output="$followup/logs/train-uniform-%j.out" cluster_continued/train.slurm)
prep=$(submit prepare_pairs sbatch --parsable --export=ALL --partition=batch --cpus-per-task=4 \
  --mem=12G --time=01:30:00 --job-name=dreams-pairs \
  --output="$followup/logs/prepare-pairs-%j.out" cluster_continued/embeddings.slurm prepare)

pair_deps=(--job-name=dreams-embed-existing)
uniform_deps=(--job-name=dreams-e50-uniform)
if [[ ! -s "$followup/pairs-sha256.txt" ]]; then pair_deps+=(--dependency="afterok:$prep"); fi
if [[ ! -s "$OUT/runs/eval_uniform_50k/evaluation.json" ]]; then uniform_deps+=(--dependency="afterok:$uniform"); fi

submit eval_uniform env EVAL_CONDITION=uniform EVAL_TAG=_50k sbatch "${gpu[@]}" \
  "${uniform_deps[@]}" --mem=128G --time=04:00:00 \
  --output="$followup/logs/eval-uniform-%j.out" cluster_continued/evaluate.slurm >/dev/null
submit embed_existing sbatch "${gpu[@]}" "${pair_deps[@]}" \
  --mem=32G --time=01:00:00 \
  --output="$followup/logs/embed-existing-%j.out" cluster_continued/embeddings.slurm score existing \
  intens_p rarity rarity_only error_weighted >/dev/null

deps=''
if [[ ! -s "$OUT/runs/eval_uniform_50k/evaluation.json" ]]; then deps=":$uniform"; fi
if [[ ! -s "$followup/pairs-sha256.txt" ]]; then deps="$deps:$prep"; fi
embed_deps=(--job-name=dreams-embed-uniform)
if [[ -n "$deps" ]]; then embed_deps+=(--dependency="afterok$deps"); fi
submit embed_uniform sbatch "${gpu[@]}" "${embed_deps[@]}" \
  --mem=32G --time=01:00:00 \
  --output="$followup/logs/embed-uniform-%j.out" cluster_continued/embeddings.slurm score uniform uniform >/dev/null
