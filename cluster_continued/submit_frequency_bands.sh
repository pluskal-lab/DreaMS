#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
unset DREAMS_SCRATCH_OUT
source "$script_dir/resume_200k_config.sh"
export CONFIG="$OUT/provenance/config.sh"
source "$CONFIG"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || "$EVAL_EXPECTED_STEP" != 200000 || "$EVAL_BATCHES" != 0 ]]; then
  echo 'Use the saved 200k full-evaluation configuration in the Tufts checkout.' >&2
  exit 1
fi
cd "$REPO"
for path in "$OUT"/runs/{intens_p,rarity}/last.ckpt "$OUT"/{split.npy,rarity_counts.npz}; do
  [[ -r "$path" ]] || { echo "Missing evaluation input: $path" >&2; exit 1; }
done

jobs="$OUT/frequency_band_jobs.tsv"
lock="$OUT/.submitting_frequency_bands"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
if [[ ! -e "$jobs" ]]; then printf 'stage\tjob_id\n' > "$jobs"; fi
submit_options=(--parsable --export=ALL)
if [[ -n ${DREAMS_EVAL_AFTER_OK:-} ]]; then
  submit_options+=(--dependency="afterok:$DREAMS_EVAL_AFTER_OK")
fi
for arm in intens_p rarity; do
  stage="eval_${arm}_bands"
  job=$(awk -v stage="$stage" '$1 == stage {print $2}' "$jobs")
  if [[ -z "$job" ]]; then
    if [[ -e "$OUT/runs/eval_${arm}_200k_bands/evaluation.json" ]]; then
      echo "Frequency-band results already exist for $arm." >&2
      exit 1
    fi
    job=$(EVAL_CONDITION="$arm" EVAL_TAG=_200k_bands EVAL_FREQUENCY_BANDS=1 sbatch \
      "${submit_options[@]}" --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 \
      --mem=128G --constraint=a100 --time=01:00:00 --job-name="dreams-bands-$arm" \
      --output="$OUT/logs/frequency-bands-$arm-%j.out" cluster_continued/evaluate.slurm)
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm reply: $job" >&2; exit 1; }
    printf '%s\t%s\n' "$stage" "$job" >> "$jobs"
  fi
  printf '%s\t%s\n' "$stage" "$job"
done
