#!/usr/bin/env bash
set -euo pipefail

: "${DREAMS_RUN_ROOT:?Export the Tufts scratch project directory}"
: "${DREAMS_CONDA_ENV:?Export the verified replacement Conda prefix}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
original="$DREAMS_RUN_ROOT/experiment_scratch50k"
original_config="$original/provenance/config.sh"
pairs="$original/followup_50k"
repeat="$DREAMS_RUN_ROOT/experiment_scratch50k_seed3403"

unset DREAMS_SCRATCH_OUT
source "$original_config"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || ! "$OUT" -ef "$original" ||
      "$TRAIN_INIT" != scratch || "$SEED" != 3402 || "$MAX_STEPS" != 50000 || "$EVAL_BATCHES" != 0 ]]; then
  echo 'Use the saved full-evaluation configuration from the original 50k Tufts run.' >&2
  exit 1
fi
[[ -x "$DREAMS_CONDA_ENV/bin/python" ]] || { echo "Missing Python in $DREAMS_CONDA_ENV" >&2; exit 1; }
cd "$REPO"
sha256sum --check "$original/provenance/prepared-sha256.txt"
printf '%s  %s\n' a79fed2377dd79700af149afe43ff9bd4c876abab8d6f4cf80247743eebb3e4c "$pairs/pairs.npz" \
  | sha256sum --check -

mkdir -p "$repeat/logs"
lock="$repeat/.submitting"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
jobs="$repeat/jobs.tsv"
if [[ ! -e "$jobs" ]]; then printf 'stage\tjob_id\n' > "$jobs"; fi

export CONFIG="$repeat/training_config.sh"
eval_config="$repeat/evaluation_config.sh"
training_config=$(printf 'source %q\nOUT=%q\nREUSE_PREPARED_FROM=%q\nCONDA_ENV=%q\nSEED=3403\nEVAL_EXPECTED_STEP=50000\nEMBED_PAIRS_DIR=%q\nEMBED_RESULTS_DIR=%q' \
  "$original_config" "$repeat" "$original" "$DREAMS_CONDA_ENV" "$pairs" "$repeat")
evaluation_config=$(printf 'source %q\nSEED=3402' "$CONFIG")
for file in "$CONFIG" "$eval_config"; do
  if [[ "$file" == "$CONFIG" ]]; then contents=$training_config; else contents=$evaluation_config; fi
  if [[ -e "$file" ]]; then
    if [[ $(cat "$file") != "$contents" ]]; then
      echo "Existing configuration differs: $file" >&2
      exit 1
    fi
  else
    printf '%s\n' "$contents" > "$file"
  fi
done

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

unfinished() {
  local job=$1 status
  status=$(sacct -X -j "$job" -n -P -o State,ExitCode) || return 1
  case "$status" in
    'COMPLETED|0:0') ;;
    ''|PENDING\|*|CONFIGURING\|*|RUNNING\|*|COMPLETING\|*) printf '%s\n' "$job" ;;
    *) printf 'Prerequisite job %s has status %s. See %s/logs.\n' "$job" "$status" "$repeat" >&2; return 1 ;;
  esac
}

prep=$(submit prepare sbatch --parsable --export=ALL --partition=batch --cpus-per-task=4 \
  --mem=32G --time=00:30:00 --job-name=dreams-prepare-3403 \
  --output="$repeat/logs/prepare-%j.out" cluster_continued/prepare.slurm)
prep_pending=$(unfinished "$prep")
gpu=(--parsable --export=ALL --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 --constraint=a100)
train_options=(--mem=128G --time=02:00:00)
if [[ -n "$prep_pending" ]]; then train_options+=(--dependency="afterok:$prep_pending"); fi
embedding_dependencies=''
for arm in intens_p rarity; do
  train=$(submit "train_$arm" env CONDITION="$arm" RESUME=0 sbatch "${gpu[@]}" "${train_options[@]}" \
    --job-name="dreams-s3403-$arm" --output="$repeat/logs/train-$arm-%j.out" cluster_continued/train.slurm)
  train_pending=$(unfinished "$train")
  eval_options=(--mem=128G --time=01:00:00)
  if [[ -n "$train_pending" ]]; then
    eval_options+=(--dependency="afterok:$train_pending")
    embedding_dependencies="$embedding_dependencies:$train_pending"
  fi
  submit "eval_$arm" env CONFIG="$eval_config" EVAL_CONDITION="$arm" EVAL_TAG=_50k EVAL_FREQUENCY_BANDS=0 \
    sbatch "${gpu[@]}" "${eval_options[@]}" --job-name="dreams-e3403-$arm" \
    --output="$repeat/logs/eval-$arm-%j.out" cluster_continued/evaluate.slurm >/dev/null
done

embed_options=(--mem=32G --time=01:00:00)
if [[ -n "$embedding_dependencies" ]]; then embed_options+=(--dependency="afterok$embedding_dependencies"); fi
submit embed_50k env CONFIG="$eval_config" sbatch "${gpu[@]}" "${embed_options[@]}" \
  --job-name=dreams-embed-3403 --output="$repeat/logs/embeddings-%j.out" \
  cluster_continued/embeddings.slurm score 50k_seed3403 intens_p rarity >/dev/null
