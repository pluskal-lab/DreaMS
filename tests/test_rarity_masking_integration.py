"""
Integration test: runs the REAL MaskedSpectraDataset.get_spec with rarity masking on tiny synthetic spectra.
Needs the full DreaMS environment (conda env `dreams`).   python -m pytest tests/test_rarity_masking_integration.py -v

The spectra are made up (random m/z and intensities). This tests the masking code, not the science.
"""
import random
from pathlib import Path

import h5py
import numpy as np
import pytest

import dreams.utils.data as du
import dreams.utils.rarity_masking as rm
from dreams.definitions import SPECTRUM, PRECURSOR_MZ
from dreams.utils.dformats import DataFormatA

N_SPECTRA, N_PEAKS = 40, 40          # 40 spectra with 40 real peaks each (padded to 128 like GeMS)
FRAC = 0.3


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    """Writes a tiny .hdf5 of fake spectra and a matching .npz count table.
    Every spectrum has 40 peaks of equal intensity 0.5 (plus one base peak of 1.0 at the lowest m/z).
    The LAST peak of every spectrum sits at m/z 520.5 (bin 520), and bin 520 is made RARE in the count table."""
    d = tmp_path_factory.mktemp('rarity')
    rng = np.random.default_rng(0)
    spectra = np.zeros((N_SPECTRA, 2, 128), dtype=np.float32)
    for i in range(N_SPECTRA):
        mz = np.sort(rng.uniform(50, 480, N_PEAKS))        # ascending m/z, all below 480 ...
        mz[-1] = 520.5                                       # ... except the last peak, which is in bin 520
        spectra[i, 0, :N_PEAKS] = mz
        spectra[i, 1, :N_PEAKS] = 0.5                        # all equal intensity ...
        spectra[i, 1, 0] = 1.0                               # ... except a base peak (relative intensity 1.0)
    prec = np.full(N_SPECTRA, 600.0)
    with h5py.File(d / 'fake.hdf5', 'w') as f:
        f[SPECTRUM], f[PRECURSOR_MZ] = spectra, prec
    # Count table: every bin common (1000 peaks) except bin 520, seen only 5 times.
    counts = np.full(1001, 1000)
    counts[520] = 5
    rm.save_counts(d / 'counts.npz', counts, bin_size=1.0, max_mz=1000.0, n_spectra=N_SPECTRA)
    return d


def make_ds(files, strategy, alpha=0.5, shift_p=0.0, deterministic=False):
    pre = du.SpectrumPreprocessor(dformat=DataFormatA(), n_highest_peaks=60, mz_shift_aug_p=shift_p, mz_shift_aug_max=50)
    return du.MaskedSpectraDataset(
        in_pth=files / 'fake.hdf5', dformat=DataFormatA(), ssl_objective='mask_mz_hot', spec_preproc=pre,
        mask_peaks=True, mask_intens_strategy=strategy, frac_masks=FRAC, deterministic_mask=deterministic,
        rarity_table_pth=files / 'counts.npz', rarity_alpha=alpha, rarity_max_weight=10.0)


def test_eligibility_and_exact_mask_count(files):
    ds = make_ds(files, 'rarity')
    for i in range(N_SPECTRA):
        item = ds.get_spec(i)
        real, mask = item['spec_real'], item['mask']
        eligible = (real[:, 1] > 0) & (real[:, 1] < 1)          # same rule as the original code: no padding/precursor/base peak
        assert not mask[0]                                        # precursor (row 0) never masked
        assert np.all(real[mask, 1] > 0)                          # padding never masked
        assert np.all(eligible[mask])
        assert mask.sum() == max(2, round(eligible.sum() * FRAC))   # same fixed count as the original sampler


def test_alpha_zero_matches_original_sampler_exactly(files):
    """rarity with alpha=0 must give bit-for-bit the same masks as the original 'intens_p'."""
    orig, ours = make_ds(files, 'intens_p', shift_p=1.0), make_ds(files, 'rarity', alpha=0.0, shift_p=1.0)
    for i in range(N_SPECTRA):
        random.seed(i); np.random.seed(i)
        m1 = orig.get_spec(i)['mask']
        random.seed(i); np.random.seed(i)
        m2 = ours.get_spec(i)['mask']
        assert np.array_equal(m1, m2)


def test_unshifted_mz_is_remembered(files):
    ds = make_ds(files, 'rarity', shift_p=1.0)                   # shift augmentation ALWAYS on
    item = ds.get_spec(0)
    unshifted = ds.spec_preproc.last_unshifted_mz
    shift = item['spec_real'][N_PEAKS, 0] - unshifted[N_PEAKS]    # row 0 = precursor, so real peak 39 is row 40
    assert 0 < shift <= 50                                        # a shift really was applied ...
    assert np.isclose(unshifted[N_PEAKS], 520.5, atol=1e-3)       # ... and we kept the real m/z of the rare peak


def test_rare_peak_masked_more_even_with_shift(files):
    """The last real peak (m/z 520.5, bin 520) is rare. With rarity masking it should be masked far more often than
    chance, EVEN THOUGH augmentation shifts its m/z by up to 50 Da (so the lookup must use the unshifted value)."""
    def rate(strategy):
        ds = make_ds(files, strategy, alpha=1.0, shift_p=1.0)
        hits = 0
        for i in range(N_SPECTRA):
            for rep in range(10):
                item = ds.get_spec(i)
                hits += item['mask'][N_PEAKS]                    # row 0 = precursor, so real peak 39 is row 40
        return hits / (N_SPECTRA * 10)
    base, rare = rate('intens_p'), rate('rarity')
    assert base < 0.40                                            # about 12/39 = 0.31 by chance
    assert rare > 0.60                                            # weight 10 -> much higher
