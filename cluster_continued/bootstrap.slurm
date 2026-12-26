#!/usr/bin/env bash
#SBATCH --job-name=dreams-bootstrap
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${CONFIG:?Export CONFIG before sbatch}"
source "$CONFIG"
root=$(dirname "$REPO")
if [[ -e "$CONDA_ENV" || -e "$root/inputs" || -e "$OUT" ]]; then
  echo 'Refusing to overwrite an existing environment, inputs, or experiment directory.' >&2
  exit 1
fi
module load "$CONDA_MODULE"
eval "$(conda shell.bash hook)"
export CONDA_PKGS_DIRS="$root/conda-pkgs"
mkdir -p "$root/inputs"
conda create --yes --prefix "$CONDA_ENV" python=3.11.0
conda activate "$CONDA_ENV"
cd "$REPO"
python -m pip install --no-cache-dir -e .
curl -L --fail --retry 3 -o "$INITIAL_CKPT" 'https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/ssl_model.ckpt'
curl -L --fail --retry 3 -o "$DATASET" 'https://huggingface.co/datasets/roman-bushuiev/GeMS/resolve/main/data/GeMS_A/GeMS_A10.hdf5'
bash "$REPO/cluster_continued/prepare.slurm"
