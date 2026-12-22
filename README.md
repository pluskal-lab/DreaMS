# Adaptive Masking for DreaMS

**CS166 course project · Aditya Gupta · Method C**

This repository contains my work on adaptive masking for [DreaMS](https://github.com/pluskal-lab/DreaMS), a model that learns representations of tandem mass spectra. It is based on the original DreaMS code at commit `dbec3a0`. The broader group project explored changes to DreaMS and compared them with its original approach; this fork focuses on my masking experiments.

## The idea

DreaMS learns by hiding some fragment peaks in a spectrum and predicting their mass-to-charge ratios (m/z). Its original masking policy favors high-intensity peaks. I asked: **what happens if the model practices predicting peaks that are rare in the training data or difficult to predict?**

I added rarity-weighted and error-weighted masking, then compared them with the original intensity-based policy and a uniform control. Each policy masks roughly the same number of peaks; the difference is how those peaks are selected.

## What I did

- Built a frequency table from the training split and used it to give less common m/z bins more masking weight. I tested rarity on its own and combined with peak intensity.
- Added an adaptive policy that updates masking weights using the model's recent prediction errors.
- Trained and compared five masking policies for 50,000 steps, then continued the original intensity and intensity × rarity models to 200,000 steps.
- Evaluated reconstruction of rare and common peaks, the relationship between learned embeddings and molecular similarity, and a separate molecular-property prediction task.

At 50,000 steps, intensity × rarity improved rare-peak accuracy from **0.75% to 2.21%** compared with the original policy, while overall accuracy fell from **7.42% to 6.69%**. These are results from the primary single-seed comparison, not proof of a general improvement. See the [methods and results](experiments/adaptive_masking/README.md) for the full comparisons and limitations.

## Where to find my work

| What | Files |
|---|---|
| Rarity weights and sampling | [rarity_masking.py](dreams/utils/rarity_masking.py), [data.py](dreams/utils/data.py), [build_rarity_table.py](dreams/training/build_rarity_table.py) |
| Error-weighted masking | [error_masking.py](dreams/utils/error_masking.py), [DreaMS model and checkpoint logic](dreams/models/dreams/dreams.py) |
| Training and evaluation | [train.py](dreams/training/train.py), [training arguments](dreams/training/train_argparse.py), [embedding benchmark](cluster_continued/benchmark_embeddings.py), [property regression](cluster_continued/finetune_properties.py) |
| Experiment scripts and tests | [cluster scripts](cluster_continued/), [tests](tests/) |
| Every change from the original DreaMS code | [Detailed change map](RARITY_MASKING_CHANGES.md) · [GitHub comparison](https://github.com/silver250/DreaMS-rarity-masking/compare/dbec3a0...rarity-masking) |

## Explore or reproduce

- [Methods, results, and archived metrics](experiments/adaptive_masking/README.md)
- [Reproduction guide](REPRODUCIBILITY.md) and [Slurm instructions](cluster_continued/README.md)
- [Original DreaMS README](UPSTREAM_README.md) and [DreaMS paper](https://doi.org/10.1038/s41587-025-02663-3)

The reproduction guide identifies the data, checkpoints, and environment records that are not included in this repository.
