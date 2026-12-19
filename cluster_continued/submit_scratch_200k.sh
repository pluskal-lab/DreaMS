#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
unset DREAMS_SCRATCH_OUT
export CONFIG="$script_dir/resume_200k_config.sh"
source "$CONFIG"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || "$OUT" == "$SCRATCH_50K_RUN" || "$TRAIN_INIT" != scratch ]]; then
  echo 'Use the original Tufts scratch checkout and a separate experiment output directory.' >&2
  exit 1
fi
cd "$REPO"
for path in "$SCRATCH_50K_RUN"/runs/{intens_p,rarity}/last.ckpt \
  "$EMBED_PAIRS_DIR"/{pairs.npz,pairs-sha256.txt}; do
  [[ -r "$path" ]] || { echo "Missing 50k input: $path" >&2; exit 1; }
done

mkdir -p "$OUT/logs"
lock="$OUT/.submitting"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
jobs="$OUT/jobs.tsv"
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

prep=$(submit prepare_resume sbatch --parsable --export=ALL --partition=batch --cpus-per-task=4 \
  --mem=32G --time=02:00:00 --job-name=dreams-prepare-200k \
  --output="$OUT/logs/prepare-%j.out" cluster_continued/prepare.slurm)
gpu=(--parsable --export=ALL --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --constraint=a100)
wait_for=''
for arm in intens_p rarity; do
  train_options=(--job-name="dreams-s200-$arm")
  if [[ ! -s "$OUT/provenance/resume-sha256.txt" ]]; then train_options+=(--dependency="afterok:$prep"); fi
  train=$(submit "train_$arm" env CONDITION="$arm" RESUME=1 sbatch "${gpu[@]}" "${train_options[@]}" \
    --mem=128G --time=04:00:00 --output="$OUT/logs/train-$arm-%j.out" cluster_continued/train.slurm)

  eval_options=(--job-name="dreams-e200-$arm")
  if [[ ! -s "$OUT/runs/eval_${arm}_200k/evaluation.json" ]]; then
    eval_options+=(--dependency="afterok:$train")
    wait_for="$wait_for:$train"
  fi
  submit "eval_$arm" env EVAL_CONDITION="$arm" EVAL_TAG=_200k sbatch "${gpu[@]}" "${eval_options[@]}" \
    --mem=128G --time=04:00:00 --output="$OUT/logs/eval-$arm-%j.out" \
    cluster_continued/evaluate.slurm >/dev/null
done

embed_options=(--job-name=dreams-embed-200k)
if [[ -n "$wait_for" ]]; then embed_options+=(--dependency="afterok$wait_for"); fi
submit embed_200k sbatch "${gpu[@]}" "${embed_options[@]}" \
  --mem=32G --time=01:00:00 --output="$OUT/logs/embeddings-%j.out" \
  cluster_continued/embeddings.slurm score 200k intens_p rarity >/dev/null
