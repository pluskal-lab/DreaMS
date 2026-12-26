#!/usr/bin/env bash
#SBATCH --job-name=dreams-eval-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
if [[ -e "$CONDA_ENV" ]]; then
  echo "Refusing to overwrite existing environment: $CONDA_ENV" >&2
  exit 1
fi
module load "$CONDA_MODULE"
eval "$(conda shell.bash hook)"
export CONDA_PKGS_DIRS="${DREAMS_REPAIR_PKGS_DIR:-$(dirname "$REPO")/conda-repair-pkgs}"
conda create --yes --copy --prefix "$CONDA_ENV" python=3.11.0
conda activate "$CONDA_ENV"
cd "$REPO"
python -m pip install --no-cache-dir -e .
python -c 'import encodings, h5py, rdkit, torch, pytorch_lightning, dreams.training.train; print("DreaMS evaluation imports OK", flush=True)'
python -m pip freeze > "$OUT/provenance/full-eval-repair-pip-freeze.txt"
python --version > "$OUT/provenance/full-eval-repair-python-version.txt" 2>&1
