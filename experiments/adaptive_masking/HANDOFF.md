# Method C research handoff

## Start here

- Read the [change map](../../RARITY_MASKING_CHANGES.md) for the code, rationale, and tests.
- Use the [methods and results](README.md) and the adjacent JSON archives for report numbers.
- Use the [Slurm guide](../../cluster_continued/README.md) and [HPC working agreement](../../cluster_continued/HPC_AGENT_HANDOFF.md) for deployment and operation.

This branch is based on upstream DreaMS commit `dbec3a0`. The initial rarity implementation is commit `4f149f6`. The published code uses a configurable project root. Each experiment's cluster `provenance/` directory captures the effective config, source archive, Python and package versions, and input hashes used by that run.

## What ran

| Experiment | Conditions | Evidence to cite |
|---|---|---|
| 50k random initialization | Original intensity, uniform, intensity × rarity, frequency only, error-weighted | [Full masked-peak and frozen embedding results](results_50k.json) |
| 200k matched resume | Original intensity and intensity × rarity, resumed from their 50k checkpoints | [Full masked-peak and frozen embedding results](results_200k.json) |
| 1k warm start | Original intensity and intensity × rarity from the published SSL checkpoint, plus starting checkpoint evaluation | [Full masked-peak results](results_continuation_full.json) |

Use the five-arm 50k comparison as the primary study. The 200k pair tests whether the main comparison persists with training. The published-checkpoint continuation is a separate experiment with different initialization and budget. The rare-peak improvement recurs in both regimes and comes with a reduction in overall reconstruction accuracy. Intensity × rarity has the highest observed embedding correlation at 50k and leads the matched pair at 200k. Report seed 3402 and the limits of pair resampling, the GeMS row split, and overlap with labeled pretraining sources.

## Reproduce or extend on Slurm

1. Export `DREAMS_RUN_ROOT` as an absolute project directory under permitted scratch. The configured scratch checkout is `$DREAMS_RUN_ROOT/DreaMS_adaptive50k`. Set up the [environment and public inputs](../../cluster_continued/README.md#public-resources-and-tufts-setup) before submitting. The tested setup used Python 3.11, the pinned `setup.py` dependencies, and the Tufts Miniforge module.
2. Keep `split.npy`, `rarity_counts.npz`, `last.ckpt`, `pairs.npz`, evaluation JSON, `jobs.tsv`, and the provenance directories together on the cluster or backed up to authorized project storage. Paths within the published JSON use `$DREAMS_RUN_ROOT`. Datasets and checkpoints stay in cluster storage or their public release.
3. Use one A100 and 128 GB host RAM for the GeMS-A10 training and masked-peak jobs on Tufts. Frozen embedding jobs used one A100 and 32 GB host RAM. The 50k training runs took 57–67 minutes per arm, and the matched 150k-step extension took about 2h50m per arm before queueing. Error weighting uses a single training process and zero data-loader workers.
4. Preserve the 50k checkpoints when extending training. Use a separate output directory, restore optimizer and scheduler from copies, and verify the final checkpoint's global step. Restarting a mid-epoch run can change sampler position.
5. Review `sacct` state and exit code along with output files. Record the exact Slurm IDs and inspect the first failed stage before retrying dependent jobs. For comparisons, check matched peak counts and the embedding manifest SHA-256.

| Job sequence | Entry point |
|---|---|
| Fresh 50k pretraining using prepared GeMS inputs | [`submit_scratch_50k.sh`](../../cluster_continued/submit_scratch_50k.sh) |
| Uniform 50k arm and five-arm frozen embedding comparison | [`submit_scratch_followup.sh`](../../cluster_continued/submit_scratch_followup.sh) |
| Matched 200k extension and evaluation | [`submit_scratch_200k.sh`](../../cluster_continued/submit_scratch_200k.sh) |
| Frozen precursor-mass control | [`submit_mass_control.sh`](../../cluster_continued/submit_mass_control.sh) |
| Full 200k evaluation grouped by frequency band | [`submit_frequency_bands.sh`](../../cluster_continued/submit_frequency_bands.sh) |

## Work in progress and decisions to preserve

1. **Precursor-mass control.** Submission was reported and the result is pending review. Reuse the original pair manifest, score the two 200k checkpoints and mass-gap baseline on all pairs and the 1,250 closest pairs, then report the subset size and its mass-gap range.
2. **Frequency bands.** The two 200k scoring jobs are prepared. Verify each band's denominator matches across arms, sum the bands back to the complete 200k evaluation, and keep empty or low-support bands visible in the results. The original cutoff still divides the rare and common groups.
3. **Supervised property regression.** Follow the [fine-tuning plan](fine_tuning_plan.md). Compare both 200k checkpoints and the published SSL checkpoint on the same supervised split. Reproduce the 11-property task and distinguish a MassSpecGym adaptation from the original paper's MoNA/NIST20 benchmark. Preflight the HDF5 loader, train-only scaling, and held-out scoring.
4. **Repeatability.** If compute and the deadline permit, repeat original intensity and intensity × rarity at 50k using one new shared seed. Reuse the fixed split, masking evaluation, and embedding pair manifest. Preserve seed 3402 as the initial comparison.

For the course report, keep the verified results independent of in-flight jobs. Include the exact branch or commit used for the code link. Archive later results with the job IDs, checkpoint steps, and denominators that establish the comparison.
