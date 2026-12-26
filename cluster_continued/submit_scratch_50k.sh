#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export CONFIG="$script_dir/scratch_50k_config.sh"
unset DREAMS_SCRATCH_OUT
source "$CONFIG"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" ]]; then
  echo "Run this launcher from $REPO/cluster_continued on Tufts." >&2
  exit 1
fi
cd "$REPO"

conditions=(intens_p rarity rarity_only error_weighted)
if [[ -d "$OUT" ]]; then
  if [[ -f "$OUT/jobs.tsv" ]] && awk '$1 == "eval_error_weighted" { found=1 } END { exit !found }' "$OUT/jobs.tsv"; then
    cat "$OUT/jobs.tsv"
    exit
  fi
  if [[ -f "$OUT/conditions.txt" ]] && grep -qx error_weighted "$OUT/conditions.txt"; then
    echo "The launcher already started an error-weighted submission in $OUT. Check its job records." >&2
    exit 1
  fi
  if [[ ! -f "$OUT/jobs.tsv" ]] || ! awk '
    $1 ~ /^eval_(intens_p|rarity|rarity_only)$/ { submitted[$1]=1 }
    END { exit length(submitted) != 3 }
  ' "$OUT/jobs.tsv"; then
    echo "Found a partial submission in $OUT. Check its job records before submitting additional jobs." >&2
    exit 1
  fi
  export DREAMS_SCRATCH_OUT="$DREAMS_RUN_ROOT/experiment_error50k"
  source "$CONFIG"
  conditions=(error_weighted)
fi

# If the repair is still queued, preparation waits for it. An absent or broken
# environment also fails preparation before any dependent GPU job can start.
prep_options=(--export=ALL)
if [[ -n ${ENV_REPAIR_JOB_ID:-} ]]; then
  [[ "$ENV_REPAIR_JOB_ID" =~ ^[0-9]+$ ]] || { echo 'ENV_REPAIR_JOB_ID must be a Slurm job ID.' >&2; exit 1; }
  if [[ $(squeue -h -j "$ENV_REPAIR_JOB_ID" -o '%i' 2>/dev/null || true) == "$ENV_REPAIR_JOB_ID" ]]; then
    prep_options+=(--dependency="afterok:$ENV_REPAIR_JOB_ID")
  fi
fi
if ! mkdir "$OUT"; then
  echo "Could not create $OUT. If already submitted, check $OUT/jobs.tsv." >&2
  exit 1
fi
mkdir "$OUT/logs"
printf '%s\n' "${conditions[@]}" > "$OUT/conditions.txt"
jobs="$OUT/jobs.tsv"
printf 'stage\tjob_id\n' > "$jobs"

prep=$(sbatch --parsable --partition=batch --cpus-per-task=4 --mem=32G \
  --time=04:00:00 --output="$OUT/logs/prepare-%j.out" \
  "${prep_options[@]}" cluster_continued/prepare.slurm)
prep=${prep%%;*}
printf 'prepare\t%s\n' "$prep" | tee -a "$jobs"

gpu=(--parsable --export=ALL --partition=gpu --gpus=1 --ntasks=1 \
  --cpus-per-task=4 --mem=128G --constraint=a100)
for condition in "${conditions[@]}"; do
  train=$(CONDITION="$condition" RESUME=0 sbatch "${gpu[@]}" --dependency="afterok:$prep" \
    --job-name="dreams-s50-$condition" --time=04:00:00 \
    --output="$OUT/logs/train-$condition-%j.out" cluster_continued/train.slurm)
  train=${train%%;*}
  printf 'train_%s\t%s\n' "$condition" "$train" | tee -a "$jobs"
  evaluation=$(EVAL_CONDITION="$condition" EVAL_TAG=_50k sbatch "${gpu[@]}" \
    --dependency="afterok:$train" --job-name="dreams-e50-$condition" --time=04:00:00 \
    --output="$OUT/logs/eval-$condition-%j.out" cluster_continued/evaluate.slurm)
  printf 'eval_%s\t%s\n' "$condition" "${evaluation%%;*}" | tee -a "$jobs"
done
