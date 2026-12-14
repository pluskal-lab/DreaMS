"""
Build the m/z-bin count table used by rarity-weighted masking (our code, see RARITY_MASKING_CHANGES.md).

What it does:
    reads spectra from a DreaMS pre-training .hdf5 file, preprocesses them exactly like pre-training does
    (keep the 60 highest peaks, relative intensities, NO shift augmentation, no precursor), and counts how many
    peaks fall into each 1 Da m/z bin.  The counts are saved to an .npz file.

Because GeMS-A10 has ~24M spectra, we only read a subset: `--n_spectra` spectra, taken as evenly spaced blocks
of consecutive rows over the whole file (so we do not only see the first few experiments in the file).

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


def iter_unshifted_mzs(dataset_pth, spec_preproc, n_spectra, block):
    """Yield, for each chosen spectrum, the m/z values of its real (non-padding) peaks."""
    with h5py.File(dataset_pth, 'r') as f:
        total = f[SPECTRUM].shape[0]
        n_spectra = min(n_spectra, total)
        n_blocks = max(1, n_spectra // block)
        starts = np.linspace(0, max(total - block, 0), n_blocks).astype(int)   # evenly spaced blocks
        for start in tqdm(starts, desc='Reading blocks of spectra'):
            for spec in f[SPECTRUM][start:start + block]:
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
    args = parser.parse_args()

    dformat = DataFormatA()
    spec_preproc = du.SpectrumPreprocessor(dformat=dformat, n_highest_peaks=args.max_peaks_n)

    mzs = iter_unshifted_mzs(args.dataset_pth, spec_preproc, args.n_spectra, args.block)
    counts = rm.count_mz_bins(mzs, bin_size=args.bin_size, max_mz=dformat.max_mz)
    rm.save_counts(args.out_pth, counts, args.bin_size, dformat.max_mz, args.n_spectra)
    print(f'Saved {args.out_pth}: {counts.sum()} peaks counted in {len(counts)} bins of {args.bin_size} Da.')


if __name__ == '__main__':
    main()
