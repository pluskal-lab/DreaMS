"""
Quick, NO-TRAINING check of what each masking strategy actually does (our code, see RARITY_MASKING_CHANGES.md).

It runs the real MaskedSpectraDataset.get_spec for several strategies on some spectra and reports, per strategy:
  * mean number of masked peaks          (should be identical for intens_p, uniform and rarity: fixed mask count)
  * % of masked peaks that are "rare"    (a peak is rare if its 1 Da m/z bin is among the rarest 25% of all peaks)
  * mean intensity of masked peaks       (does the strategy still favor strong peaks?)
  * leakage in bits                      KL( bins of masked peaks || bins of all peaks ). It measures how much the
                                         *choice of which peaks are hidden* already tells you about the hidden m/z bin.
                                         'uniform' is the noise floor (it has no preference at all).

With no --dataset_pth it makes SYNTHETIC spectra (skewed m/z distribution so that some bins are rare). Synthetic
numbers only show that the code behaves as designed, they say nothing about real mass spectra.
With --dataset_pth it uses real spectra from a DreaMS-format .hdf5 (e.g. a GeMS subset) in the same way.

Run from the repo root:   python experiments/rarity_masking_check/check_masking.py [--dataset_pth FILE.hdf5]
Takes a few seconds on the synthetic data.
"""
import argparse
import tempfile
from pathlib import Path

import h5py
import numpy as np

import dreams.utils.data as du
import dreams.utils.rarity_masking as rm
from dreams.definitions import SPECTRUM, PRECURSOR_MZ
from dreams.utils.dformats import DataFormatA


def make_synthetic_hdf5(path, n=2000, n_peaks=60, seed=0):
    """Fake spectra: most peaks at low m/z (common bins), a few at high m/z (rare bins). Intensities are skewed."""
    rng = np.random.default_rng(seed)
    spectra = np.zeros((n, 2, 128), dtype=np.float32)
    for i in range(n):
        kind = rng.choice(3, size=n_peaks, p=[0.70, 0.25, 0.05])
        mz = np.where(kind == 0, rng.normal(150, 40, n_peaks),
                      np.where(kind == 1, rng.uniform(50, 600, n_peaks), rng.uniform(600, 950, n_peaks)))
        mz = np.clip(np.sort(mz), 50, 990)
        spectra[i, 0, :n_peaks] = mz
        spectra[i, 1, :n_peaks] = rng.lognormal(0, 1, n_peaks)
    with h5py.File(path, 'w') as f:
        f[SPECTRUM], f[PRECURSOR_MZ] = spectra, np.full(n, 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_pth', type=Path, default=None)
    ap.add_argument('--n_spectra', type=int, default=2000)
    ap.add_argument('--repeats', type=int, default=10, help='Masks drawn per spectrum.')
    ap.add_argument('--out_pth', type=Path, default=Path('rarity_masking_check_results.md'))
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp())
    if args.dataset_pth is None:
        data_pth, source = tmp / 'synthetic.hdf5', 'SYNTHETIC spectra'
        make_synthetic_hdf5(data_pth, n=args.n_spectra)
    else:
        data_pth, source = args.dataset_pth, f'real spectra from {args.dataset_pth.name}'

    dformat = DataFormatA()
    pre_nosh = du.SpectrumPreprocessor(dformat=dformat, n_highest_peaks=60)        # no shift: used to count bins
    with h5py.File(data_pth, 'r') as f:
        raw = f[SPECTRUM][:args.n_spectra]

    # 1) count table (same steps as build_rarity_table.py)
    def unshifted_mzs():
        for spec in raw:
            out = pre_nosh(spec, prec_mz=None, augment=False, high_form=False)
            yield out[out[:, 1] > 0, 0]
    counts = rm.count_mz_bins(unshifted_mzs(), bin_size=1.0, max_mz=dformat.max_mz)
    rm.save_counts(tmp / 'counts.npz', counts, 1.0, dformat.max_mz, len(raw))

    # "rare peak" = peak whose bin count is in the lowest 25% of per-peak counts
    peak_counts = np.repeat(counts, counts)                # one entry per peak, holding its bin's count
    rare_bin = counts <= np.quantile(peak_counts, 0.25)

    # 2) run each strategy with the published pre-training augmentation (20% chance of a shift up to 50 Da)
    strategies = [('intens_p (original)', 'intens_p', 0.5), ('uniform (control)', 'uniform', 0.5),
                  ('rarity alpha=0.5', 'rarity', 0.5), ('rarity alpha=1.0', 'rarity', 1.0)]
    rows = []
    p_all = None
    for label, strat, alpha in strategies:
        pre = du.SpectrumPreprocessor(dformat=dformat, n_highest_peaks=60, mz_shift_aug_p=0.2, mz_shift_aug_max=50)
        ds = du.MaskedSpectraDataset(
            in_pth=data_pth, dformat=dformat, ssl_objective='mask_mz_hot', spec_preproc=pre, mask_peaks=True,
            mask_intens_strategy=strat, frac_masks=0.3, deterministic_mask=False, n_samples=len(raw),
            rarity_table_pth=tmp / 'counts.npz', rarity_alpha=alpha, rarity_max_weight=10.0)
        n_masked, masked_bins, masked_int, all_bins = [], [], [], []
        np.random.seed(0)
        for i in range(len(raw)):
            for _ in range(args.repeats):
                item = ds.get_spec(i)
                m = item['mask']
                bins = rm.mz_to_bin(ds.spec_preproc.last_unshifted_mz, 1.0, len(counts))     # UNSHIFTED bins
                real = item['spec_real'][:, 1]
                elig = (real > 0) & (real < 1)
                n_masked.append(m.sum()); masked_bins.append(bins[m]); masked_int.append(real[m])
                all_bins.append(bins[elig])
        masked_bins, masked_int, all_bins = map(np.concatenate, (masked_bins, masked_int, all_bins))
        if p_all is None:                                           # distribution of bins over ALL eligible peaks
            p_all = np.bincount(all_bins, minlength=len(counts)) + 1e-9
            p_all = p_all / p_all.sum()
        q = np.bincount(masked_bins, minlength=len(counts)) + 1e-9
        q = q / q.sum()
        kl_bits = float(np.sum(q * np.log2(q / p_all)))
        rows.append((label, np.mean(n_masked), 100 * rare_bin[masked_bins].mean(), masked_int.mean(), kl_bits))

    header = f'Masking check on {source} ({len(raw)} spectra x {args.repeats} masks each, 30% masked, shift aug 20%/50 Da)\n'
    table = ('| strategy | mean # masked | % masked peaks that are rare | mean intensity of masked | leakage (bits) |\n'
             '|---|---|---|---|---|\n' +
             '\n'.join(f'| {r[0]} | {r[1]:.2f} | {r[2]:.1f} | {r[3]:.3f} | {r[4]:.4f} |' for r in rows))
    print(header + table)
    args.out_pth.write_text(header + '\n' + table + '\n')
    print(f'\nSaved to {args.out_pth}')


if __name__ == '__main__':
    main()
