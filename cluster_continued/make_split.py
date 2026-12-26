#!/usr/bin/env python3
"""Make a reproducible validation mask for one fixed HDF5 dataset."""
import argparse
from pathlib import Path
import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--dataset', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--val_fraction', type=float, default=0.01)
p.add_argument('--seed', type=int, default=3402)
a = p.parse_args()
if not 0 < a.val_fraction < 1:
    p.error('val_fraction must be between 0 and 1')
with h5py.File(a.dataset, 'r') as f:
    n = len(f['spectrum'])
if n < 2:
    p.error('dataset needs at least two spectra')
n_val = max(1, min(n - 1, round(n * a.val_fraction)))
mask = np.zeros(n, dtype=bool)
mask[np.random.default_rng(a.seed).choice(n, n_val, replace=False)] = True
a.out.parent.mkdir(parents=True, exist_ok=True)
if a.out.exists():
    raise FileExistsError(f'Refusing to overwrite {a.out}; use a new experiment directory')
with a.out.open('wb') as f:
    np.save(f, mask)
print(f'{a.out}: {n - n_val} training rows, {n_val} validation rows; seed={a.seed}')
