#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
unset DREAMS_SCRATCH_OUT
source "$script_dir/resume_200k_config.sh"
export CONFIG="$OUT/provenance/config.sh"
source "$CONFIG"
if [[ ! "$script_dir" -ef "$REPO/cluster_continued" || "$EVAL_EXPECTED_STEP" != 200000 ]]; then
  echo 'Use the saved 200k configuration in the original Tufts checkout.' >&2
  exit 1
fi
cd "$REPO"

for path in "$OUT"/runs/{intens_p,rarity}/last.ckpt "$EMBED_PAIRS_DIR"/{pairs.npz,pairs-sha256.txt}; do
  [[ -r "$path" ]] || { echo "Missing benchmark input: $path" >&2; exit 1; }
done
job_record="$OUT/mass_control_job.tsv"
lock="$OUT/.submitting_mass_control"
mkdir "$lock" || exit 1
trap 'rmdir "$lock"' EXIT
if [[ -s "$job_record" ]]; then
  cat "$job_record"
  exit
fi
if [[ -e "$OUT/embeddings_precursor_mass_control.json" ]]; then
  echo 'The precursor-mass evaluation output already exists.' >&2
  exit 1
fi

submit_options=(--parsable --export=ALL)
if [[ -n ${DREAMS_EVAL_AFTER_OK:-} ]]; then
  submit_options+=(--dependency="afterok:$DREAMS_EVAL_AFTER_OK")
fi
job=$(sbatch "${submit_options[@]}" --partition=gpu --gpus=1 --ntasks=1 \
  --cpus-per-task=4 --mem=32G --constraint=a100 --time=01:00:00 \
  --job-name=dreams-mass-control --output="$OUT/logs/precursor-control-%j.out" \
  cluster_continued/embeddings.slurm score precursor_mass_control --precursor-mass-control intens_p rarity)
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm reply: $job" >&2; exit 1; }
printf 'embed_mass_control\t%s\n' "$job" | tee "$job_record"
