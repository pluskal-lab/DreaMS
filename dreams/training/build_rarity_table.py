"""
Build the m/z-bin count table used by rarity-weighted masking (our code, see RARITY_MASKING_CHANGES.md).

What it does:
    reads spectra from a DreaMS pre-training .hdf5 file, preprocesses them exactly like pre-training does
    (keep the 60 highest peaks, relative intensities, NO shift augmentation, no precursor), and counts how many
    peaks fall into each 1 Da m/z bin.  The counts are saved to an .npz file.

Because GeMS-A10 has ~24M spectra, we count up to `--n_spectra` evenly spaced eligible rows.
When a split mask is supplied, validation rows are excluded.

Example (run from the dreams/ folder, like pre_train.sh does):
    python3 training/build_rarity_table.py --dataset_pth ../data/GeMS/GeMS_A/GeMS_A10.hdf5 \
        --out_pth ../data/GeMS/GeMS_A10_mz_bin_counts.npz --n_spectra 1000000
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

import dreams.utils.data as du
import dreams.utils.rarity_masking as rm
from dreams.definitions import SPECTRUM
from dreams.utils.dformats import DataFormatA


def iter_unshifted_mzs(dataset_pth, spec_preproc, n_spectra, block, val_mask=None):
    """Yield, for each chosen spectrum, the m/z values of its real (non-padding) peaks."""
    with h5py.File(dataset_pth, 'r') as f:
        total = f[SPECTRUM].shape[0]
        if val_mask is not None and (val_mask.dtype != np.bool_ or val_mask.shape != (total,)):
            raise ValueError('Split must be a boolean array with one entry per dataset row.')
        eligible = np.flatnonzero(~val_mask) if val_mask is not None else np.arange(total)
        n_spectra = min(n_spectra, len(eligible))
        if n_spectra <= 0 or block <= 0:
            raise ValueError('n_spectra, block, and the training split must be positive.')
        # Evenly spaced individual training rows, grouped into contiguous HDF5 reads.
        chosen = eligible[np.linspace(0, len(eligible) - 1, n_spectra, dtype=np.int64)]
        for start in tqdm(range(0, total, block), desc='Reading spectra'):
            lo, hi = np.searchsorted(chosen, [start, start + block])
            if lo == hi:
                continue
            spectra = f[SPECTRUM][start:min(start + block, total)]
            for spec in spectra[chosen[lo:hi] - start]:
                out = spec_preproc(spec, prec_mz=None, augment=False, high_form=False)   # shape (n_peaks, 2)
                yield out[out[:, 1] > 0, 0]                                             # drop padding rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_pth', type=Path, required=True, help='Pre-training .hdf5 (e.g. GeMS_A10.hdf5)')
    parser.add_argument('--out_pth', type=Path, required=True, help='Output .npz file')
    parser.add_argument('--n_spectra', type=int, default=1_000_000)
    parser.add_argument('--max_peaks_n', type=int, default=60, help='Must match --max_peaks_n of pre-training.')
    parser.add_argument('--bin_size', type=float, default=1.0, help='m/z bin width in Da.')
    parser.add_argument('--block', type=int, default=10_000, help='Rows read from the file at once.')
    parser.add_argument('--split_mask_pth', type=Path, help='Boolean .npy split: True = validation; excluded from counts.')
    args = parser.parse_args()

    dformat = DataFormatA()
    spec_preproc = du.SpectrumPreprocessor(dformat=dformat, n_highest_peaks=args.max_peaks_n)

    val_mask = np.load(args.split_mask_pth, allow_pickle=False) if args.split_mask_pth else None
    with h5py.File(args.dataset_pth, 'r') as f:
        n_available = len(f[SPECTRUM]) if val_mask is None else int((~val_mask).sum())
    mzs = iter_unshifted_mzs(args.dataset_pth, spec_preproc, args.n_spectra, args.block, val_mask)
    counts = rm.count_mz_bins(mzs, bin_size=args.bin_size, max_mz=dformat.max_mz)
    args.out_pth.parent.mkdir(parents=True, exist_ok=True)
    rm.save_counts(args.out_pth, counts, args.bin_size, dformat.max_mz, min(args.n_spectra, n_available))
    print(f'Saved {args.out_pth}: {counts.sum()} peaks counted in {len(counts)} bins of {args.bin_size} Da.')


if __name__ == '__main__':
    main()
