# Reproducing Method C

Use the `rarity-masking` branch of [our repository](https://github.com/silver250/DreaMS-rarity-masking/tree/rarity-masking), not the upstream `main` branch. Record the commit used with `git rev-parse HEAD`. The [change map](RARITY_MASKING_CHANGES.md) identifies our code; the [methods and results](experiments/adaptive_masking/README.md) define each experiment and link its archived metrics.

## Environment and inputs

The reported runs used Python 3.11, PyTorch 2.2.1 with CUDA 12.1, and an A100 on Tufts Slurm. The installation specifies most direct dependency versions in `setup.py`; `msml` is now pinned to a Git commit for future installations. That commit was selected after the runs and has not been verified against their saved environment. Transitive dependencies are not locked. The original `pip-freeze.txt`, Python version, input hashes, configuration and source snapshot were saved in each run's cluster `provenance/` directory; they are not included here. Obtain those records to reconstruct the historical environment, and do not assume a fresh installation is identical.

```bash
git clone --branch rarity-masking https://github.com/silver250/DreaMS-rarity-masking.git
cd DreaMS-rarity-masking
conda create -n dreams python=3.11.0 --yes
conda activate dreams
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_rarity_masking.py tests/test_error_masking.py tests/test_embedding_benchmark.py tests/test_rarity_masking_integration.py
```

For GPU training, install a compatible CUDA-enabled PyTorch build and confirm CUDA inside an allocated GPU job. A successful installation or unit test is not a full reproduction. The cluster guide describes [public GeMS and checkpoint downloads](cluster_continued/README.md#public-resources-and-tufts-setup), the HDF5 fields, configuration and resource requirements. The embedding and property tasks also use the public [MassSpecGym Murcko split](https://huggingface.co/datasets/roman-bushuiev/GeMS/blob/main/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5).

The original split, frequency table, pair manifest, trained checkpoints and full environment records were stored on Tufts scratch, not in this repository. Keep copies together with their recorded hashes and input data; access and long-term availability have not been independently verified. Recreating them may produce a new run rather than the exact reported artifacts. The published SSL checkpoint is available separately from the authors. Do not commit large data or model files to Git.

## Runs

1. Follow the [Slurm guide](cluster_continued/README.md) to configure paths, prepare a fixed split and training-only rarity table, and run a 10-step smoke test. Check imports, finite loss, CUDA, and the checkpoint before longer jobs. Save the generated provenance and input hashes.
2. For the five-arm 50k study, use [`submit_scratch_50k.sh`](cluster_continued/submit_scratch_50k.sh) and [`submit_scratch_followup.sh`](cluster_continued/submit_scratch_followup.sh). The supplied Tufts configuration expects an existing prepared continuation run, environment and specific directory layout; adapt the configuration for a fresh setup as described in the Slurm guide. Preserve the split, table, checkpoints, evaluation outputs and pair manifest.
3. For the two-arm 200k extension use [`submit_scratch_200k.sh`](cluster_continued/submit_scratch_200k.sh). It resumes the 50k checkpoints with optimizer and scheduler state; do not overwrite those checkpoints. The original runs used seed 3402. Resume may change the sampler position.
4. The same guide covers frozen embeddings, precursor-mass control and frequency bands. Property regression uses [`property_regression.slurm`](cluster_continued/property_regression.slurm): prepare a shared manifest, run its smoke stage, then train each of `intens_p`, `rarity`, and `published` for 25,000 steps with batch size 16. It assumes the documented Tufts layout and a specific module; adapt paths and module for another system. The dataset checksum is checked by the script.
5. The optional seed-3403 launch and recovery scripts assume the saved seed-3402 Tufts run and evaluation environment. The local archive contains embedding results and the rarity reconstruction result; the original-intensity reconstruction retry was not verified at the last handoff. Do not report a completed matched reconstruction comparison without checking that result.

Archived JSON outputs contain the metrics, sample counts and available hashes, but not the full predictions or checkpoints. The property comparison used the same 45,185 held-out spectra and a single supervised seed; the frozen embedding bootstrap resamples pairs, not independent training runs. See the [results](experiments/adaptive_masking/README.md) for the interpretation and other limitations.
