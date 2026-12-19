"""
Tests for the pure-numpy part of rarity masking (dreams/utils/rarity_masking.py).
Needs only numpy + pytest, no GPU and no DreaMS data:   python -m pytest tests/test_rarity_masking.py -v
"""
import importlib.util
from pathlib import Path

import numpy as np

# Load the module straight from its file so this test does not need the full DreaMS environment (torch, rdkit, ...).
_path = Path(__file__).resolve().parents[1] / 'dreams' / 'utils' / 'rarity_masking.py'
_spec = importlib.util.spec_from_file_location('rarity_masking', _path)
rm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm)


def test_mz_to_bin():
    assert list(rm.mz_to_bin([0.2, 1.0, 123.4, 999.99], bin_size=1.0, n_bins=1001)) == [0, 1, 123, 999]
    assert list(rm.mz_to_bin([50.0, 124.9], bin_size=2.0, n_bins=500)) == [25, 62]
    assert rm.mz_to_bin([5000.0], bin_size=1.0, n_bins=1001)[0] == 1000   # past the end -> last bin


def test_count_mz_bins():
    spectra = [np.array([100.2, 100.9, 250.0]), np.array([100.5, 999.0])]
    counts = rm.count_mz_bins(spectra, bin_size=1.0, max_mz=1000.0)
    assert len(counts) == 1001
    assert counts[100] == 3 and counts[250] == 1 and counts[999] == 1
    assert counts.sum() == 5


def test_weights_rare_bins_get_bigger_weight():
    counts = np.array([0, 1, 10, 1000, 100000])
    w = rm.counts_to_weights(counts, alpha=0.5, max_weight=1e9)
    assert np.all(np.diff(w) < 0)            # more common -> smaller weight, strictly


def test_weights_alpha_zero_is_all_ones():
    counts = np.array([0, 1, 10, 1000])
    assert np.allclose(rm.counts_to_weights(counts, alpha=0.0), 1.0)


def test_weights_are_capped():
    counts = np.array([0, 0, 5000, 5000, 5000])
    w = rm.counts_to_weights(counts, alpha=1.0, max_weight=10.0)
    assert w.max() == 10.0 and np.all(w > 0)


def test_probs_sum_to_one_and_prefer_rare_bins():
    weights = np.ones(1001)
    weights[300] = 5.0                                   # bin 300 is "rare"
    intensities = np.array([0.5, 0.5])                   # same intensity ...
    p = rm.rarity_sampling_probs(intensities, np.array([100.3, 300.7]), weights)
    assert np.isclose(p.sum(), 1.0)
    assert np.isclose(p[1] / p[0], 5.0)                  # ... so only the weight decides: 5x more likely


def test_alpha_zero_gives_original_intensity_proportional_probs():
    counts = np.random.default_rng(0).integers(0, 1000, size=1001)
    weights = rm.counts_to_weights(counts, alpha=0.0)
    intens = np.array([0.9, 0.3, 0.1, 0.05])
    mzs = np.array([120.1, 250.5, 333.3, 410.9])
    original = intens / intens.sum()                     # what the original DreaMS sampler uses
    assert np.array_equal(rm.rarity_sampling_probs(intens, mzs, weights), original)   # exactly equal, not just close


def test_rarity_only_uses_bin_weights_alone():
    weights = np.array([1.0, 2.0, 8.0])
    mzs = np.array([0.2, 2.5, 2.6])
    assert np.allclose(rm.rarity_sampling_probs(None, mzs, weights), np.array([1, 8, 8]) / 17)


def test_frequency_bands_partition_counts_and_correct_predictions():
    bands = rm.FrequencyBandMetrics(2579.0)
    assert all(row['accuracy'] is None for row in bands.results())
    counts = np.array([0, 0, 99, 100, 2579, 2580, 9999, 10_000, 99_999, 100_000, 4])
    correct = np.array([True, False, True, False, True, True, False, True, False, True, False])
    for batch in (slice(None, 5), slice(5, None)):
        bands.add(counts[batch], correct[batch])
    rows = bands.results()
    assert [
        (row['min_training_count'], row['max_training_count'], row['n_peaks'], row['correct'])
        for row in rows
    ] == [
        (0, 0, 2, 1), (1, 99, 2, 1), (100, 999, 1, 0), (1000, 2579, 1, 1),
        (2580, 9999, 2, 1), (10_000, 99_999, 2, 1), (100_000, None, 1, 1),
    ]
    assert sum(row['correct'] for row in rows) == int(correct.sum())
    assert sum(row['n_peaks'] for row in rows) == len(counts)


def test_rare_peaks_are_masked_more_often():
    """Same intensity everywhere; one peak is in a rare bin. Over many draws it should be masked most often."""
    weights = np.ones(1001)
    weights[400] = 5.0
    mzs = np.array([100.5, 200.5, 300.5, 400.5, 500.5, 600.5, 700.5, 800.5, 900.5, 950.5])
    p = rm.rarity_sampling_probs(np.full(10, 0.5), mzs, weights)
    rng = np.random.default_rng(1)
    hits = np.zeros(10)
    for _ in range(5000):
        hits[rng.choice(10, size=3, replace=False, p=p)] += 1       # fixed mask count (3), like DreaMS
    assert hits.argmax() == 3                                        # index 3 is the rare 400.5 peak
    assert hits[3] > 1.5 * np.delete(hits, 3).mean()
