# Method C · Adaptive masking in DreaMS

This branch extends [upstream DreaMS](https://github.com/pluskal-lab/DreaMS/tree/dbec3a0). We ask whether changing which fragment peaks DreaMS masks helps it reconstruct underrepresented m/z bins and learn embeddings that better reflect molecular similarity.

**Start with the [methods and results](experiments/adaptive_masking/README.md), [research handoff](experiments/adaptive_masking/HANDOFF.md), or [Slurm reproduction guide](cluster_continued/README.md).**

## What changed and why

DreaMS masks roughly 30% of eligible fragments and predicts their hidden m/z classes. For the matched experiments we held the peak eligibility, mask count, objective, model, and training budget fixed while changing the training sampler.

| Training condition | Sampling weight | Comparison it supports |
|---|---|---|
| `intens_p` | Relative peak intensity | Published DreaMS baseline |
| `uniform` | Equal weight per eligible peak | Control for removing intensity weighting |
| `rarity` | Relative intensity × rarity | Effect of adding frequency information to DreaMS |
| `rarity_only` | Rarity | Effect of adding frequency information to uniform sampling |
| `error_weighted` | Relative intensity × recent masked-peak error weight | Effect of adapting the sampler to model errors |

Rarity weights use counts of preprocessed, unshifted fragments in 1 Da bins from up to one million evenly spaced **training** rows. The default weight is proportional to `(count + 1)^(-0.5)`, normalized by the median weight among observed bins and capped at 10. Alpha zero recovers intensity sampling in the multiplicative arm and equal weights in the frequency-only arm.

Error weighting uses intensity sampling through step 5,000 and records exact-bin misses in unshifted 1 Da bins. Weights refresh every 500 steps. The update discounts earlier counts by 0.9, shrinks each bin's miss rate toward the global rate using 50 prior observations, then divides the smoothed rate by the global rate and clips to [0.5, 2.0]. Error state is checkpointed. This implementation shares sampler state in one training process with zero data-loader workers.

The 1% validation split is saved before counting bins. Retention-order partners stay within the split. Checkpoints are evaluated with deterministic uniform masks and no shift augmentation, so reported accuracy uses common inputs. Frozen embeddings are scored against Morgan Tanimoto on the same saved MassSpecGym spectrum pairs.

## Where to find the changes

| Area | Files and entry points | Reason |
|---|---|---|
| Rarity weights and frequency bands | [`dreams/utils/rarity_masking.py`](dreams/utils/rarity_masking.py), `counts_to_weights`, `rarity_sampling_probs`, `FrequencyBandMetrics` | Apply frequency weights and show where reconstruction changes across training-count ranges |
| Data and masks | [`dreams/utils/data.py`](dreams/utils/data.py), `SpectrumPreprocessor`, `MaskedSpectraDataset` | Preserve unshifted m/z for bin lookup, apply the new samplers, and restrict retention pairs to the split |
| Error statistics and checkpoint state | [`dreams/utils/error_masking.py`](dreams/utils/error_masking.py) and [`dreams/models/dreams/dreams.py`](dreams/models/dreams/dreams.py), `spec_ssl_step`, `training_step`, checkpoint hooks | Use prior prediction misses to update future masks and resume adaptive runs |
| Fixed split and frequency table | [`cluster_continued/make_split.py`](cluster_continued/make_split.py) and [`dreams/training/build_rarity_table.py`](dreams/training/build_rarity_table.py) | Create reproducible train-only weights and a common validation partition |
| Training and exact-bin evaluation | [`dreams/training/train_argparse.py`](dreams/training/train_argparse.py) and [`dreams/training/train.py`](dreams/training/train.py) | Expose experiment flags, initialize or resume checkpoints, record CSV metrics, and score common masks |
| Compatibility fix | [`dreams/utils/spectra.py`](dreams/utils/spectra.py), `to_classes` | Return the class count when requested by the masked-m/z head |
| Frozen embeddings and mass control | [`cluster_continued/benchmark_embeddings.py`](cluster_continued/benchmark_embeddings.py) | Fix the molecule pairs across models, compare embedding similarity, and test the closest precursor-mass quartile |
| Property regression | [`cluster_continued/finetune_properties.py`](cluster_continued/finetune_properties.py), [`cluster_continued/property_regression.slurm`](cluster_continued/property_regression.slurm), `LabeledSpectraDataset.__len__` in `dreams/utils/data.py` | Prepare a shared property task, fine-tune and score models, and fix the dataset length |
| Second seed | [`cluster_continued/submit_scratch_50k_seed_3403.sh`](cluster_continued/submit_scratch_50k_seed_3403.sh), [`cluster_continued/recover_scratch_50k_seed_3403_evals.sh`](cluster_continued/recover_scratch_50k_seed_3403_evals.sh) | Repeat the two main arms and recover failed evaluation jobs |
| Cluster execution and provenance | [`cluster_continued/`](cluster_continued/) | Configure repeatable Slurm preparation, training, evaluation, and checkpoint snapshots |
| Verification | [`tests/`](tests/) and [`experiments/rarity_masking_check/`](experiments/rarity_masking_check/) | Check sampling, shift handling, adaptive state, deterministic evaluation pairs, and score summaries |

The sampling sites retain `RARITY MASKING CHANGE` comments from the initial implementation. Later experiment logic has `Method C` comments at the integration points. For every committed line changed from upstream, see the [full GitHub comparison](https://github.com/silver250/DreaMS-rarity-masking/compare/dbec3a0...rarity-masking). Added project files are new in their entirety.

## Quick checks

```bash
python -m pytest -q tests/test_rarity_masking.py tests/test_error_masking.py tests/test_embedding_benchmark.py
python -m pytest -q tests/test_rarity_masking_integration.py
```

The integration check imports the full DreaMS environment. For real runs, use the saved split with `--split_mask_pth`, build the table with the same split, and start from the [Slurm guide](cluster_continued/README.md). Verified 50k, 200k, and full continuation metrics are in the [experiment archive](experiments/adaptive_masking/README.md).

## Interpretation and references

The rarity arms target unshifted m/z frequency, which differs from relative intensity. The table defines rarity within the retained top-60 peaks. A row holdout measures reconstruction on those held-out rows, while the frozen embedding benchmark measures alignment with molecular similarity on a released labeled fold. Training used one seed, and molecules recur across embedding pairs.

- Bushuiev et al., [DreaMS](https://doi.org/10.1038/s41587-025-02663-3), describes the original sampler and downstream evaluation.
- Kosmopoulou et al., [Frequency-Informed Training](https://arxiv.org/abs/2509.05056), motivates giving less frequent targets more weight.
- Edman and Fraser, [Mask and You Shall Receive](https://arxiv.org/abs/2510.20475), motivates updating mask weights from prediction errors.
