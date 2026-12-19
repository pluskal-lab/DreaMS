# Adaptive masking experiments on Slurm

For the user's HPC working agreement and handoff procedures, see [HPC_AGENT_HANDOFF.md](HPC_AGENT_HANDOFF.md). Confirm the actual access method, account, host, storage and input paths before carrying out cluster-specific commands.

The Tufts runs completed the five-arm 50k experiment, the two-arm 200k extension, and the two-arm 1k warm-start comparison. See the [results archive](../experiments/adaptive_masking/README.md) and [research handoff](../experiments/adaptive_masking/HANDOFF.md). Smoke-test a new cluster environment with its actual inputs before submitting a long run.

The warm-start comparison uses identical weights from the published SSL checkpoint and a fresh optimizer and schedule. The from-scratch comparison initializes matched arms with the same seed. The 200k extension restores optimizer and scheduler state from copies of the 50k checkpoints. Use a compatible SSL checkpoint for the warm start. The worker loads those weights strictly.

The 1% held-out row split is fixed before building a rarity table from up to one million evenly spaced **training rows**. Counts use top-60 preprocessing, 1 Da bins, and no shift augmentation. Weighting uses alpha 0.5 and cap 10. Retention-order sampling stays inside each split. The published SSL checkpoint had already trained on GeMS-A10, and the evaluation split measures held-out rows during continuation.

## Public resources and Tufts setup

The authors publish [ssl_model.ckpt (1.39 GB)](https://huggingface.co/roman-bushuiev/DreaMS/tree/main) and [GeMS-A10 (14.6 GB)](https://huggingface.co/datasets/roman-bushuiev/GeMS/tree/main/data/GeMS_A). Use the official release for the warm-start checkpoint. The pinned `msml` dependency is needed to deserialize its older class references. Verify compatibility with a short run when setting up a new environment.

For example, from a directory with adequate space on the cluster (subject to its download/network policy):

```bash
mkdir -p /path/to/research-storage/dreams-input
cd /path/to/research-storage/dreams-input
curl -L --fail --continue-at - -o ssl_model.ckpt https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/ssl_model.ckpt
curl -L --fail --continue-at - -o GeMS_A10.hdf5 https://huggingface.co/datasets/roman-bushuiev/GeMS/resolve/main/data/GeMS_A/GeMS_A10.hdf5
```

Set `INITIAL_CKPT` and `DATASET` to these files. These downloads and decompression/loading can exceed a home quota; verify free space and CPU memory before downloading. If you obtain another file for a small pilot, inspect its HDF5 fields first: public 50k/500k files are not established to have the retention-order fields this pipeline needs.

[Tufts lists](https://rtguides.it.tufts.edu/hpc/compute/partition.html) the public CPU partition as `batch` and GPU partition as `gpu`, with a normal maximum job time of 48 hours. Inspect `sinfo` and your own account with `sacctmgr show associations where user=$USER` on the cluster; add `--account=...` only if your allocation requires it. Follow the [Tufts conda guide](https://rtguides.it.tufts.edu/hpc/application/10-condaenv.html) for available modules and creating an environment. Set `CONDA_MODULE` to the actual module name if batch jobs need `module load` before conda.

## 1. Put the files on the cluster

Clone the `rarity-masking` branch into a path accessible from compute nodes, or transfer its checkout from your computer after replacing the host and paths:

```bash
rsync -av --exclude .git --exclude '__pycache__' /path/to/DreaMS/ USER@CLUSTER:/path/to/DreaMS/
```

Confirm the environment supports the checkout (the pinned requirements are in `setup.py`). The HDF5 must have `spectrum`, `precursor_mz`, `RT`, and `name` fields for this configuration. The loader reads the whole file into CPU memory on each process, so request host memory separately from GPU memory. The Tufts training jobs requested 128 GB of host memory for one A100.

If you do not already have the environment, the upstream installation instructions use Python 3.11. On a suitable Tufts compute allocation with network access, load an available conda module and run:

```bash
module avail miniforge
# module load THE_AVAILABLE_MINIFORGE_MODULE
conda create -n dreams python=3.11.0 --yes
conda activate dreams
cd /path/to/DreaMS
python -m pip install -e .
```

Installation includes pinned dependencies and a Git-hosted `msml` package; it can take time and requires network access. If pip selects a CPU-only PyTorch build, follow Tufts' current GPU/PyTorch setup guidance and verify CUDA inside the smoke-test job. Do not proceed until imports and checkpoint deserialization work.

## 2. Configure

```bash
cd /path/to/DreaMS
cp cluster_continued/config.example.sh /path/to/experiment-config.sh
# Edit all paths and settings in /path/to/experiment-config.sh
export CONFIG=/path/to/experiment-config.sh
source "$CONFIG"
python -c 'import torch, pytorch_lightning, h5py, dreams; print("torch", torch.__version__, "CUDA", torch.cuda.is_available())'
```

Activate the same conda environment first. The CUDA check is expected to be false on a login node without GPUs; check it inside the GPU job. `OUT` should be a new empty directory on shared scratch. Start with one GPU and a small batch; specify the actual account, partition, time and memory in the `sbatch` commands below, according to your cluster. `GPUS` must equal the `--gpus` and `--ntasks` allocation. Set one task per GPU. All paths in the config must be absolute. Keep a copy of the config and record commit/patch and data/checkpoint identities. Keep the full SSL checkpoint and GeMS data separate from Git.

## 3. Prepare the split and table

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION --time=04:00:00 --mem=32G cluster_continued/prepare.slurm
```

Adjust resources after checking dataset size. Wait for success, then confirm `$OUT/split.npy` and `$OUT/rarity_counts.npz` exist. Preparation refuses to overwrite the split. If the table fails after split creation, rerun just the table command below in a suitable CPU allocation (or use a new `OUT`):

The preparation job also saves `provenance/config.sh`, a snapshot of source code, installed package versions, Python version, and SHA-256 hashes of the input dataset and starting checkpoint. Hashing the entire dataset takes extra I/O time. Preserve the split, table, provenance directory, SLURM logs, per-run metrics, and final checkpoints for the paper. After the runs, record job IDs, GPU model, wall time, whether each run reached the same step, and any deviations. The git commit file is populated only if the checkout includes Git metadata; the source archive records the actual transferred code either way.

```bash
python -m dreams.training.build_rarity_table --dataset_pth "$DATASET" --out_pth "$OUT/rarity_counts.npz" --split_mask_pth "$OUT/split.npy" --n_spectra 1000000 --max_peaks_n 60 --bin_size 1.0
```

## 4. Smoke test first

For a new smoke-test `OUT`, prepare its split/table as above. Set `MAX_STEPS=10`, `CHECKPOINT_EVERY=10`, `WARMUP_STEPS=5` in its config. Submit the two primary conditions; run the optional uniform condition only after these are working. In this and subsequent examples replace resource placeholders and request sufficient memory, GPUs and wall time:

```bash
for condition in intens_p rarity; do
  CONDITION="$condition" sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
    --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=64G --time=01:00:00 cluster_continued/train.slurm
done
```

Check each job's SLURM output for a compatible checkpoint, GPU use, finite losses, no errors, and `runs/<condition>/last.ckpt`. Check elapsed time per step after startup to choose a budget that fits the queue and deadline. If the dataset loads too slowly or runs out of memory, coordinate a smaller dataset with the team and regenerate the split and table. Multi-GPU performance and SLURM settings have not been verified here; one GPU avoids distributed-launch complications. GPU batch size is per process.

## 5. Actual runs

Use a **new** `OUT` and run preparation, or copy the validated split and table from the smoke test if using the identical file. Pick a fixed `MAX_STEPS` divisible by `CHECKPOINT_EVERY` and use the same config for every condition. Ensure the jobs get the same GPU type and resources. Submit the same loop as above with enough wall time. These are separate jobs; use `squeue -u "$USER"`, `sacct -j JOB_ID`, and `cat slurm-JOB_ID.out` to check them. Do not compare a smoke-test checkpoint with a full-run checkpoint.

A stopped job can be resumed from its own saved optimizer/scheduler state by resubmitting that condition with `RESUME=1`, the same config, dataset, code and checkpoint. `MAX_STEPS` is the **total**, not additional steps. Resume does not guarantee identical sampler/RNG position to an uninterrupted run. Jobs checkpoint every `CHECKPOINT_EVERY` steps, so work after the last save can be lost on timeout. Never change the condition or initial checkpoint when resuming.

```bash
CONDITION=rarity RESUME=1 sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=64G --time=04:00:00 cluster_continued/train.slurm
```

Confirm both primary logs reached the **same requested global step** before interpreting or evaluating. `last.ckpt` is the final matched-step checkpoint if each run completed. `metrics/version_*/metrics.csv` contains training logs; losses under different masking distributions aren't direct comparisons of model quality.

## 6. Evaluate with the same masks

After both primary runs succeed, submit:

```bash
sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --gpus=1 --ntasks=1 --cpus-per-task=4 --mem=64G --time=02:00:00 cluster_continued/evaluate.slurm
```

The script evaluates the starting checkpoint and both primary final checkpoints, plus the uniform checkpoint if it exists, with identical deterministic **uniform** masks, no shift augmentation, and the same held-out rows. Each `runs/eval_<name>/evaluation.json` contains overall, rare-bin and common-bin masked-peak exact-bin accuracy and peak counts. Rare means a training-table bin count at or below the median over observed bins; bins not observed in training are rare. `EVAL_BATCHES=100` evaluates the same first 100 held-out batches, not necessarily a representative sample; use 0 to evaluate all when time permits. These are peak-level accuracies, not independent sample sizes or confidence intervals. Deterministic masks use the upstream code's precursor-mass-based seed; different spectra can share seeds. With one training seed, report results as preliminary, and state the evaluation split and provenance limitations.

This does **not** implement a molecular-similarity or property-prediction benchmark. Use the group's existing independently held-out evaluation pipeline for the starting checkpoint and both primary checkpoints if time allows; otherwise explicitly report it as future work. Do not describe the masked-peak result as evidence that downstream embeddings improved.

## Optional follow-ups

### From-scratch comparison at 50,000 steps

Export `DREAMS_RUN_ROOT` as the absolute project directory and put the scratch checkout at
`$DREAMS_RUN_ROOT/DreaMS_adaptive50k`, then run `bash cluster_continued/submit_scratch_50k.sh`
from there. The bundled config uses the environment at `$DREAMS_RUN_ROOT/conda-eval-repair` and copies the
continuation split and training-only count table after checking the dataset hash. It queues four training
jobs and one full held-out evaluation per training job. If the previous three-arm launcher already queued
all three pairs of jobs, the new launcher adds just the error-weighted arm under `experiment_error50k`.
Both earlier launchers use their own checkouts. Set `ENV_REPAIR_JOB_ID` before submission if
preparation should wait for a currently queued environment-repair job.
Set the environment and prepared-run paths in `scratch_50k_config.sh` to the existing locations
if the continuation preparation or environment is stored under a different name.

| Condition | Sampling weight among eligible peaks |
|---|---|
| `intens_p` | Peak intensity |
| `rarity` | Peak intensity × m/z bin rarity weight |
| `rarity_only` | m/z bin rarity weight |
| `error_weighted` | Peak intensity × recent m/z bin error weight |

Both rarity conditions look up the same softened inverse-frequency weights using unshifted m/z. All four
use fixed-size masks, seed 3402, the same architecture, and random initialization. The from-scratch
learning-rate schedule peaks at 0.0001 after 5,000 steps, then decays with the inverse square root of step.

The error-weighted arm samples by intensity alone for 5,000 steps while counting exact-bin misses on
masked training peaks in unshifted 1 Da bins. It then updates the weights every 500 steps. Each refresh
discounts earlier counts by 0.9 and smooths each bin toward the global miss rate using 50 prior observations.
Weights are the smoothed bin miss rate divided by the global rate, clipped to [0.5, 2.0]. The training
process shares the weights with the dataset on one GPU and zero loader workers. The checkpoint includes
the weights and both accumulated and pending counts. Held-out evaluation uses the common uniform masks.

The experiment directory `experiment_scratch50k` contains `jobs.tsv`, Slurm logs, and provenance. Each arm
keeps its optimizer and scheduler state in `runs/<condition>/last.ckpt`. Its evaluation is
`runs/eval_<condition>_50k/evaluation.json`. Check all three evaluations before making comparisons.
Preserve the 50k checkpoints before resuming from them. The learning-rate schedule can continue with a
new total step budget and the same warmup parameters. Sampler position after resume may differ from an
uninterrupted run.

### Uniform control and frozen embedding benchmark

Run `bash cluster_continued/submit_scratch_followup.sh` from the original
`DreaMS_adaptive50k` checkout after copying the follow-up files there. The launcher uses the
saved 50,000-step configuration to train the uniform control and evaluate it with the same
held-out masks as the original four arms. It records all follow-up job IDs under
`experiment_scratch50k/followup_50k/jobs.tsv`. Rerunning the launcher reuses recorded IDs.

The benchmark uses the published [MassSpecGym Murcko-histogram split](https://huggingface.co/datasets/roman-bushuiev/GeMS/blob/main/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5).
Preparation selects one protonated spectrum per distinct molecular connectivity from the released
holdout fold, then samples 5,000 distinct pairs as evenly as possible across 0.025-wide Morgan
Tanimoto bins. It uses radius-2, 4,096-bit fingerprints and a fixed seed. Every checkpoint
scores the same saved pair manifest and must be at global step 50,000.

The score jobs use final precursor-token embeddings from unmasked spectra and report Pearson
correlations of cosine and inverse Euclidean similarity with molecular Tanimoto, following
DreaMS Extended Data Fig. 3 with MassSpecGym in place of NIST20. The pair bootstrap intervals
describe resampling of this pair set. Molecules recur across pairs and the experiment uses one
training seed. Independence from GeMS-A10 pretraining has not been established.

`embeddings_existing.json` covers the four completed arms and `embeddings_uniform.json` covers
the uniform run. Both are in `followup_50k/`. Verify that their benchmark SHA-256 hashes match
before comparing them.

### Matched extension to 200,000 steps

`bash cluster_continued/submit_scratch_200k.sh` from the Tufts `DreaMS_adaptive50k` checkout
queues preparation, continuation of the original intensity and intensity × rarity arms,
one full masked-peak evaluation per arm, and the frozen embedding evaluation.
`resume_200k_config.sh` takes the original hyperparameters from the saved 50k configuration.
Preparation verifies both 50k checkpoints have optimizer and scheduler state, copies them to
`experiment_scratch200k/resume_inputs/`, and checks the saved split, rarity table and pair manifest.
The new `runs/<condition>/last.ckpt` paths start empty. The two runs resume optimizer and scheduler
state and take another 150,000 steps. Sampler position after resume may differ from an uninterrupted run.

Both evaluation paths check for step 200,000. The masked-peak JSON files use tag `_200k`. The
combined embedding result is `experiment_scratch200k/embeddings_200k.json` and uses the same pair
manifest as the 50k comparator. The existing 50k evaluation and checkpoint paths stay available.
The new launcher records IDs in `experiment_scratch200k/jobs.tsv`. Repeat invocations print the
saved IDs and submit missing stages.

### Precursor-mass control at 200,000 steps

`bash cluster_continued/submit_mass_control.sh` submits one frozen scoring job using the 200k
original intensity and intensity × rarity checkpoints and the original 5,000 MassSpecGym pairs.
It evaluates negative absolute precursor m/z difference as a mass-only similarity score.
The model scores and the mass-only score are also evaluated on the 1,250 pairs with the
smallest mass gap, with ties ordered by the shared manifest. The result includes the subset
size, median and maximum precursor m/z gaps, and pair-bootstrap intervals.

The job ID is recorded in `experiment_scratch200k/mass_control_job.tsv`. Its output is
`experiment_scratch200k/embeddings_precursor_mass_control.json`.

### Frequency-band reconstruction at 200,000 steps

`bash cluster_continued/submit_frequency_bands.sh` schedules one full held-out evaluation
per 200k checkpoint using the saved config and the same deterministic uniform masks as the
original evaluation. Each masked peak is grouped by the count of its true, unshifted 1 Da
bin in the training table. The bands for this experiment are 0, 1–99, 100–999, 1,000–2,579,
2,580–9,999, 10,000–99,999, and 100,000 or more. The two reports give correct counts,
denominators, and exact-class accuracy within each band. The first four bands cover rare peaks.

Result files are `experiment_scratch200k/runs/eval_<condition>_200k_bands/evaluation.json`.
The launcher's job IDs are in `experiment_scratch200k/frequency_band_jobs.tsv`. Match the
band denominators across models and check the totals against the original 200k evaluation.

### Additional continuation conditions

After the matched primary runs and their evaluation complete, run `CONDITION=uniform` using the same config and total steps, then rerun `evaluate.slurm`. The uniform masks cover all eligible peaks; this is not identical to the published intensity-thresholded uniform ablation.

Error-weighted masking was evaluated in the 50k from-scratch comparison. Use a single training process and zero loader workers for the shared adaptive state. Its warmup, refresh schedule, and checkpoint behavior are described above.
