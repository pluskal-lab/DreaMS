# Rarity-weighted masking: what we changed in DreaMS, and why

This file describes ONE change to the DreaMS pre-training code. Everything we touched is marked in the code with
`>>> RARITY MASKING CHANGE (our code)` ... `<<< END RARITY MASKING CHANGE` comments, so you can search for
`RARITY MASKING CHANGE` to see every edit.

Upstream code: https://github.com/pluskal-lab/DreaMS, commit `dbec3a0` (the base of this branch).
Nothing here has been trained. This is a code change plus tests only.

## 1. Background in plain words

DreaMS learns from unlabeled mass spectra with a "fill in the blank" game:
1. take a spectrum (a list of fragment peaks, each with an m/z and an intensity),
2. hide the m/z of about 30% of the peaks (this is "masking"),
3. ask the model to predict the hidden m/z values from the remaining peaks.

The question this change asks: **which peaks should we hide?**

The published DreaMS picks peaks to hide with probability proportional to their intensity
(`--mask_intens_strategy intens_p`), so strong peaks get hidden more often than weak ones.

## 2. What we changed

We added a new option, `--mask_intens_strategy rarity`. With it, the chance of hiding a peak is

    probability  is proportional to  intensity  x  rarity weight of the peak's m/z bin

* **m/z bin**: m/z is cut into 1 Da bins (m/z 123.4 is in bin 123).
* **Rarity weight**: we count how many peaks fall into each bin across training spectra. Bins with few peaks get a bigger
  weight. Formula (see `counts_to_weights` in `dreams/utils/rarity_masking.py`):
  `weight = (1 / (count + 1)) ** alpha`, divided by the median weight, then capped at `max_weight`.
* `alpha` (default 0.5) sets how strong this is. **`alpha = 0` gives weight 1 everywhere, which is exactly the original
  DreaMS sampler.** This is how we check we did not break anything, and it lets us say the only difference to the baseline is rarity.
* `max_weight` (default 10) stops very rare bins from dominating, because very rare peaks are often just noise.

What stays the same: the number of masked peaks per spectrum (30% of eligible peaks), which peaks are eligible (no padding,
no precursor), the focal loss, the model, the m/z shift augmentation. Only the sampling probabilities change.

### Why "intensity x rarity" and not "rarity only"?
With rarity only, we would change two things at once (we would also stop preferring strong peaks) and could not tell which
one caused a difference. The DreaMS authors already tested uniform sampling among peaks with intensity above 0.1
(Extended Data Fig. 3d) and it was not better. Multiplying keeps the original behavior as the special case `alpha = 0`.
This is our choice, not something taken from a paper.

### Low intensity and rare m/z are different things
A weak peak can sit in a very common m/z bin, and a strong peak can sit in a rare one. Rarity looks only at the m/z bin.

## 3. Files changed (line numbers are for this branch)

| File | What | Why |
|---|---|---|
| `dreams/utils/rarity_masking.py` (new) | 3 small numpy functions: count bins, counts to weights, weights to sampling probabilities | The whole idea lives here, readable without installing anything |
| `dreams/utils/data.py` ~L101, L157 | `SpectrumPreprocessor` remembers the m/z values from **before** the random shift augmentation (`last_unshifted_mz`) | DreaMS sometimes adds a random 0 to 50 Da to ALL m/z values. Rarity must be looked up with the real m/z, not the shifted one |
| `dreams/utils/data.py` ~L1032, L1088 | `MaskedSpectraDataset` takes `rarity_table_pth`, `rarity_alpha`, `rarity_max_weight` and loads the count table | Config for the new strategy |
| `dreams/utils/data.py` ~L1197 | The sampling rule: new `elif` branch for `'rarity'` | The actual change. The original `intens_p` and uniform branches behave as before (rewritten as if/elif/else for clarity) |
| `dreams/training/train_argparse.py`, `train.py` | 3 new flags passed to the dataset | So the strategy can be switched on from the command line |
| `dreams/training/build_rarity_table.py` (new) | Builds the bin-count table from a pre-training `.hdf5` | Table is built once and reused |
| `tests/test_rarity_masking.py` (new) | Unit tests, numpy only | Fast checks of the three functions |
| `tests/test_rarity_masking_integration.py` (new) | Runs the real `get_spec` on tiny fake spectra | Checks the hook inside DreaMS |
| `experiments/rarity_masking_check/` (new) | Seconds-long script comparing what each strategy masks | A no-training sanity check |

## 4. How to use it (not run on real data yet)

```bash
# 1. Count m/z bins once, from a subset of the pre-training data (1M spectra, evenly spaced blocks)
python3 training/build_rarity_table.py --dataset_pth ../data/GeMS/GeMS_A/GeMS_A10.hdf5 \
    --out_pth ../data/GeMS/GeMS_A10_mz_bin_counts.npz --n_spectra 1000000

# 2. Pre-train as in dreams/training/pre_train.sh, but replace "--mask_intens_strategy intens_p" with:
#    --mask_intens_strategy rarity --rarity_table_pth ../data/GeMS/GeMS_A10_mz_bin_counts.npz \
#    --rarity_alpha 0.5 --rarity_max_weight 10
# Baseline = the unchanged pre_train.sh.  Uniform control = "--mask_intens_strategy uniform".
```

## 5. Tests and checks that were actually run

```bash
python -m pytest tests/test_rarity_masking.py -v                        # 8 passed, numpy only
python -m pytest tests/test_rarity_masking_integration.py -v            # needs the dreams conda env
python experiments/rarity_masking_check/check_masking.py                # a few seconds, synthetic spectra
```
The integration test checks: exact number of masked peaks, no padding or precursor masked, `alpha = 0` gives masks identical to
the original sampler, the unshifted m/z is remembered under forced shift augmentation, and a rare-bin peak is masked more
often even when augmentation shifts it. We confirmed the last test **fails** if the code is deliberately changed to use the
shifted m/z (rate falls to chance, 0.32), so it does detect that bug.

Honest limits: in the sandbox where this was developed the full DreaMS environment (torch, rdkit, ...) could not be installed,
so the integration test and check script were run with those heavy packages replaced by stubs (numpy and h5py real).
They should be re-run once in the real `dreams` conda environment. Spectra used so far are synthetic.
No model was trained, so we do not know if this helps. See `experiments/rarity_masking_check/results_synthetic.md`.

## 6. Known caveats

* **Information leak.** Which peaks get hidden now depends on the hidden peak's own m/z bin, so the pattern of masks can
  tell the model something about the answer (masked peaks tend to be in rarer bins). The original sampler uses only the
  visible intensity, so it has no such leak. `check_masking.py` reports this in bits. Using a softened `alpha` and a cap limits it.
  This only affects pre-training, because no peaks are masked during downstream use.
* **Rare is not always useful.** Very rare m/z values can be noise or contaminants.
* **Table source.** DreaMS makes its train/val split at random while training, so there is no fixed training partition.
  The table is counted from the pre-training file, which includes the small random validation part. Downstream test sets
  (NIST20, MassSpecGym) are never used for counting.
* **Top-60 only.** Rarity only changes which of the already kept 60 peaks are hidden. It cannot bring back dropped peaks.
* **Base peak is never masked.** The original code excludes peaks with relative intensity of exactly 1 (`< 1`), which also
  excludes the base peak. We kept that behavior unchanged so the baseline stays identical.
* Masks are random each epoch in the published run (`--deterministic_mask` is not set).

## 7. Where the idea comes from (and what we did NOT take from it)

* Kosmopoulou et al., *Masked Diffusion Language Models with Frequency-Informed Training* (BabyLM 2025, arXiv:2509.05056).
  Idea taken: make rarer tokens more likely to be masked, and soften the weights so very rare tokens do not dominate.
  Differences: they rank tokens by frequency, rescale weights to match a target masking rate, and mask each token
  independently (so the number masked varies). We use bin counts and keep DreaMS's fixed mask count. It is a text model,
  so it does not show this works for mass spectra. Its own gains were small.
* The published DreaMS paper (Bushuiev et al., Nature Biotechnology 2025) is the baseline: intensity-proportional masking of
  30% of m/z values, focal loss with gamma 5, 60 peaks, shift augmentation. Its Extended Data Fig. 3d already compares
  uniform sampling among peaks with intensity above 0.1, so uniform sampling is existing work.
* *Mask and You Shall Receive* (Edman and Fraser, arXiv:2510.20475) motivates a different idea (masking what the model predicts
  badly). **It is not implemented here.**
