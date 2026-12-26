#!/usr/bin/env bash
set -euo pipefail

: "${DREAMS_RUN_ROOT:?Export the Tufts scratch project directory}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
run="$DREAMS_RUN_ROOT/experiment_scratch50k_seed3403"
evaluation_config="$run/evaluation_config.sh"
recovery="$DREAMS_RUN_ROOT/eval_env_seed3403_recovery"
jobs="$run/jobs.tsv"

unset DREAMS_SCRATCH_OUT
source "$evaluation_config"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || ! "$OUT" -ef "$run" ||
      "$SEED" != 3402 || "$EVAL_EXPECTED_STEP" != 50000 || "$EVAL_BATCHES" != 0 ]]; then
  echo 'Use the saved full-evaluation configuration for the seed-3403 Tufts run.' >&2
  exit 1
fi
cd "$REPO"
for path in "$jobs" "$run"/{split.npy,rarity_counts.npz} "$run"/runs/{intens_p,rarity}/last.ckpt; do
  [[ -s "$path" ]] || { echo "Missing repeat input: $path" >&2; exit 1; }
done

lock="$run/.submitting"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
mkdir -p "$recovery"
repair_config="$run/recovery_config.sh"
contents=$(printf 'source %q\nCONDA_ENV=%q\nDREAMS_REPAIR_PKGS_DIR=%q' \
  "$evaluation_config" "$recovery/env" "$recovery/conda-pkgs")
if [[ -e "$repair_config" ]]; then
  [[ $(cat "$repair_config") == "$contents" ]] || { echo "Configuration differs: $repair_config" >&2; exit 1; }
else
  printf '%s\n' "$contents" > "$repair_config"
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

repair=$(submit repair_eval_env env CONFIG="$repair_config" sbatch --parsable --export=ALL \
  --partition=batch --cpus-per-task=4 --mem=24G --time=01:00:00 --job-name=dreams-env-3403 \
  --output="$run/logs/repair-eval-%j.out" cluster_continued/repair_eval_env.slurm)

gpu=(--parsable --export=ALL --partition=gpu --constraint=a100
     --gpus=1 --ntasks=1 --cpus-per-task=4 --time=01:00:00)
status=$(sacct -X -j "$repair" -n -P -o State,ExitCode)
case "$status" in
  'COMPLETED|0:0') grep -F 'DreaMS evaluation imports OK' "$run/logs/repair-eval-$repair.out" ;;
  ''|PENDING\|*|CONFIGURING\|*|RUNNING\|*|COMPLETING\|*) gpu+=(--dependency="afterok:$repair") ;;
  *) echo "Environment rebuild $repair has status $status. See $run/logs." >&2; exit 1 ;;
esac

export CONFIG="$evaluation_config"
export DREAMS_CONDA_ENV="$recovery/env"
for arm in intens_p rarity; do
  submit "eval_${arm}_retry1" env EVAL_CONDITION="$arm" EVAL_TAG=_50k EVAL_FREQUENCY_BANDS=0 \
    sbatch "${gpu[@]}" --mem=128G --job-name="dreams-e3403-$arm" \
    --output="$run/logs/eval-retry-$arm-%j.out" cluster_continued/evaluate.slurm >/dev/null
done
submit embed_50k_retry1 sbatch "${gpu[@]}" --mem=32G --job-name=dreams-embed-3403 \
  --output="$run/logs/embeddings-retry-%j.out" \
  cluster_continued/embeddings.slurm score 50k_seed3403 intens_p rarity >/dev/null
