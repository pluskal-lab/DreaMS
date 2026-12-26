"""
Rarity-weighted peak masking (our change to DreaMS).  See RARITY_MASKING_CHANGES.md in the repo root for the full story.

The idea in one paragraph
-------------------------
DreaMS pre-training hides ("masks") some fragment peaks and asks the model to predict their m/z.
The original code picks which peaks to hide with probability proportional to peak intensity.
Here we also make peaks more likely to be hidden when their m/z falls in a *rare* part of the
training data.  "Rare" is measured by counting how many peaks land in each 1 Da m/z bin.

Steps (each one is a small function below):
    1. count_mz_bins()          count peaks per m/z bin over (a subset of) the training spectra
    2. counts_to_weights()      turn counts into weights: rare bin -> big weight, common bin -> small weight
    3. rarity_sampling_probs()  per spectrum: probability of masking each peak = intensity * bin weight (normalized)

This file only needs numpy, so it can be read and tested without installing the full DreaMS environment.
"""
import numpy as np


# ---------------------------------------------------------------------------------------------------
# Step 0: m/z -> bin number
# ---------------------------------------------------------------------------------------------------
def mz_to_bin(mz, bin_size, n_bins):
    """Return the bin number of each m/z value, e.g. bin_size=1.0: m/z 123.4 -> bin 123.

    m/z values past the last bin are put in the last bin so that we never index out of range.
    """
    bins = np.floor(np.asarray(mz) / bin_size).astype(int)
    return np.clip(bins, 0, n_bins - 1)


# ---------------------------------------------------------------------------------------------------
# Step 1: count how often each m/z bin occurs in the training data
# ---------------------------------------------------------------------------------------------------
def count_mz_bins(list_of_mz_arrays, bin_size=1.0, max_mz=1000.0):
    """Count peaks per m/z bin.

    list_of_mz_arrays: iterable with one 1-D array per spectrum, holding the UNSHIFTED m/z values of that
                       spectrum's real fragment peaks (no padding, no precursor).
    Returns an integer array of length n_bins; entry b = number of peaks that fell into bin b.
    """
    n_bins = int(np.ceil(max_mz / bin_size)) + 1
    counts = np.zeros(n_bins, dtype=np.int64)
    for mz in list_of_mz_arrays:
        counts += np.bincount(mz_to_bin(mz, bin_size, n_bins), minlength=n_bins)
    return counts


# ---------------------------------------------------------------------------------------------------
# Step 2: counts -> weights
# ---------------------------------------------------------------------------------------------------
def counts_to_weights(counts, alpha=0.5, max_weight=10.0):
    """Turn per-bin counts into per-bin masking weights.

        raw weight  = (1 / (count + 1)) ** alpha      rare bins get a bigger weight
        weight      = raw weight / median raw weight   so a "typical" bin has weight about 1
        weight      = min(weight, max_weight)          cap, so extremely rare bins (often just noise) cannot dominate

    alpha controls how strongly rarity matters:
        alpha = 0    -> every bin gets weight 1, i.e. the original DreaMS sampler (good sanity check)
        alpha = 1    -> weight is inversely proportional to the count (strong)
        alpha = 0.5  -> our default, a softened version (square root)
    The "+ 1" means a bin that was never seen in the counts still gets a finite weight.
    """
    counts = np.asarray(counts, dtype=float)
    raw = (1.0 / (counts + 1.0)) ** alpha
    seen = counts > 0
    median = np.median(raw[seen]) if seen.any() else 1.0   # median over bins that actually occur in the data
    return np.minimum(raw / median, max_weight)


# ---------------------------------------------------------------------------------------------------
# Step 3: per-spectrum masking probabilities
# ---------------------------------------------------------------------------------------------------
def rarity_sampling_probs(intensities, unshifted_mz, weights, bin_size=1.0):
    """Probability of masking each candidate peak of ONE spectrum (the candidates are chosen by the caller).

        p(peak)  is proportional to  intensity(peak) * weight[bin of the peak's UNSHIFTED m/z]

    Keeping the intensity factor means that when alpha = 0 (all weights = 1) we get exactly the original
    DreaMS intensity-proportional sampler, so rarity is the only thing that changes.
    Pass intensities=None to sample with the bin weights alone (uniform at alpha = 0).
    """
    bins = mz_to_bin(unshifted_mz, bin_size, len(weights))
    p = weights[bins]
    if intensities is not None:
        p = np.asarray(intensities) * p
    return p / p.sum()


class FrequencyBandMetrics:
    """Accumulate peak-level accuracy by training-bin count."""

    def __init__(self, rare_cutoff):
        # Keep unseen bins separate and split the logarithmic bands at the original rare cutoff.
        self.lower = np.unique([0, 1, 100, 1000, 10_000, 100_000, int(np.floor(rare_cutoff)) + 1])
        self.total = np.zeros(len(self.lower), dtype=np.int64)
        self.correct = np.zeros(len(self.lower), dtype=np.int64)

    def add(self, counts, correct):
        bands = np.searchsorted(self.lower, counts, side='right') - 1
        self.total += np.bincount(bands, minlength=len(self.lower))
        self.correct += np.bincount(bands[correct], minlength=len(self.lower))

    def results(self):
        upper = [int(value) - 1 for value in self.lower[1:]] + [None]
        return [
            {
                'min_training_count': int(lower), 'max_training_count': highest,
                'correct': int(correct), 'n_peaks': int(total),
                'accuracy': float(correct / total) if total else None,
            }
            for lower, highest, correct, total in zip(self.lower, upper, self.correct, self.total)
        ]


# ---------------------------------------------------------------------------------------------------
# Saving / loading the count table (so it is built once and reused by every training run)
# ---------------------------------------------------------------------------------------------------
def save_counts(path, counts, bin_size, max_mz, n_spectra):
    np.savez(path, counts=counts, bin_size=bin_size, max_mz=max_mz, n_spectra=n_spectra)


def load_counts(path):
    """Returns (counts, bin_size)."""
    f = np.load(path)
    return f['counts'], float(f['bin_size'])
