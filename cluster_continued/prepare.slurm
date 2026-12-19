#!/usr/bin/env bash
#SBATCH --job-name=dreams-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
if [[ -n ${CONDA_MODULE:-} ]]; then module load "$CONDA_MODULE"; fi
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
if [[ -e "$OUT/split.npy" || -e "$OUT/provenance/config.sh" ]]; then
  echo 'Experiment already initialized. Use a new OUT or follow the documented recovery steps.' >&2
  exit 1
fi
mkdir -p "$OUT/provenance"
saved_config="$OUT/provenance/config.sh"
if [[ -n ${DREAMS_RUN_ROOT:-} ]]; then
  printf 'export DREAMS_RUN_ROOT=%q\n' "$DREAMS_RUN_ROOT" > "$saved_config"
fi
if [[ -n ${DREAMS_SCRATCH_OUT:-} ]]; then
  printf 'DREAMS_SCRATCH_OUT=%q\n' "$DREAMS_SCRATCH_OUT" >> "$saved_config"
fi
cat "$CONFIG" >> "$saved_config"
tar -czf "$OUT/provenance/source.tar.gz" --exclude='__pycache__' dreams cluster_continued setup.py
python -m pip freeze > "$OUT/provenance/pip-freeze.txt"
python --version > "$OUT/provenance/python-version.txt" 2>&1
git rev-parse HEAD > "$OUT/provenance/git-commit.txt" 2>/dev/null || true
if [[ ${TRAIN_INIT:-checkpoint} == scratch ]]; then
  sha256sum "$DATASET" > "$OUT/provenance/input-sha256.txt"
else
  sha256sum "$DATASET" "$INITIAL_CKPT" > "$OUT/provenance/input-sha256.txt"
fi
if [[ -n ${REUSE_PREPARED_FROM:-} ]]; then
  python -c 'import encodings, dreams.training.train'
  read -r dataset_hash _ < "$OUT/provenance/input-sha256.txt"
  read -r prepared_dataset_hash _ < "$REUSE_PREPARED_FROM/provenance/input-sha256.txt"
  [[ "$dataset_hash" == "$prepared_dataset_hash" ]] || { echo 'Prepared split belongs to a different dataset' >&2; exit 1; }
  cp "$REUSE_PREPARED_FROM"/{split.npy,rarity_counts.npz} "$OUT/"
  printf '%s\n' "$REUSE_PREPARED_FROM" > "$OUT/provenance/prepared-from.txt"
else
  python cluster_continued/make_split.py --dataset "$DATASET" --out "$OUT/split.npy" --seed "$SEED" --val_fraction 0.01
  python -m dreams.training.build_rarity_table --dataset_pth "$DATASET" --out_pth "$OUT/rarity_counts.npz" --split_mask_pth "$OUT/split.npy" --n_spectra 1000000 --max_peaks_n 60 --bin_size 1.0
fi
sha256sum "$OUT/split.npy" "$OUT/rarity_counts.npz" "$OUT/provenance/source.tar.gz" > "$OUT/provenance/prepared-sha256.txt"

if [[ -n ${RESUME_INPUT_DIR:-} ]]; then
  sha256sum --check "$REUSE_PREPARED_FROM/provenance/prepared-sha256.txt"
  sha256sum --check "$EMBED_PAIRS_DIR/pairs-sha256.txt"
  mkdir "$RESUME_INPUT_DIR"
  python - "$REUSE_PREPARED_FROM" "$RESUME_INPUT_DIR" "$RESUME_START_STEP" <<'PY'
from pathlib import Path
import shutil
import sys

import torch

source, destination = map(Path, sys.argv[1:3])
step = int(sys.argv[3])
for arm in ('intens_p', 'rarity'):
    checkpoint = source / 'runs' / arm / 'last.ckpt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state.get('global_step') != step or not state.get('optimizer_states') or not state.get('lr_schedulers'):
        raise ValueError(f'{checkpoint} must be at step {step} with optimizer and scheduler state.')
    del state
    with checkpoint.open('rb') as src, (destination / f'{arm}.ckpt').open('xb') as dst:
        shutil.copyfileobj(src, dst)
    print(f'Staged {arm} with optimizer and scheduler at step {step}.', flush=True)
PY
  sha256sum "$RESUME_INPUT_DIR/intens_p.ckpt" "$RESUME_INPUT_DIR/rarity.ckpt" \
    > "$OUT/provenance/resume-sha256.txt.partial"
  mv "$OUT/provenance/resume-sha256.txt.partial" "$OUT/provenance/resume-sha256.txt"
fi
