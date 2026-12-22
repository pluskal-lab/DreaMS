# DreaMS molecular-property fine-tuning plan

This is the original plan. The implemented MassSpecGym comparison and its results are summarized in the [results archive](README.md#follow-ups-and-reproducibility); the runnable code is in `cluster_continued/finetune_properties.py`.

## Question and comparison

Does intensity × rarity improve prediction of molecular properties from MS/MS spectra after supervised fine-tuning? Train the same regression head and unfreeze the same encoder layers for these three starting checkpoints:

| Arm | Starting checkpoint | Role |
|---|---|---|
| Original intensity | Our 200,000-step intensity checkpoint | Matched test of the masking policy |
| Intensity × rarity | Our 200,000-step rarity checkpoint | Matched test of the masking policy |
| Published DreaMS SSL | The authors' released `ssl_model.ckpt` | Original DreaMS reference on our supervised split |

The two 200k arms answer the masking question. The released SSL reference has a different pretraining budget and serves as a performance reference on the same downstream task.

## Task and data

Follow DreaMS Fig. 4f–g and Eq. 17 for molecular-property regression. Jointly predict the same 11 RDKit targets from the final precursor representation using mean squared error on train-normalized targets. The targets are atomic LogP, hydrogen-bond acceptors and donors, polar surface area, rotatable bonds, aromatic and aliphatic rings, fraction sp³ carbons, QED, synthetic accessibility, and Bertz complexity. Use a shared linear regression head initialized consistently across arms and fine-tune the encoder and head end to end. [DreaMS methods](https://www.nature.com/articles/s41587-025-02663-3.pdf#page=17) · [Regression head](../../dreams/models/heads/heads.py)

The paper uses MoNA and NIST20 with its Murcko-histogram split. For a direct comparison with its published scores, verify access to the matching labeled records, split membership, eligibility filters, and metric aggregation first. The public auxiliary directory contains a labeled MoNA subset and the MassSpecGym Murcko-histogram HDF5. Access to the complete paper property-regression inputs has not been verified. [Public auxiliary datasets](https://huggingface.co/datasets/roman-bushuiev/GeMS/tree/main/data/auxiliary)

The available route is to reuse the locally staged `MassSpecGym_MurckoHist_split.hdf5` and report a DreaMS-style task on MassSpecGym. Reserve the release's Murcko holdout for the final property evaluation. If checkpoint selection is needed, create a fixed development subset from its training fold, grouping by molecular connectivity. Precompute the 11 targets once from valid structures and use exactly the same eligible records for every arm. Fit scaling ranges on the inner training split and reuse them for development and holdout. Fine-tune the released SSL checkpoint alongside our models so all three have directly comparable MassSpecGym scores. [MassSpecGym HDF5](https://huggingface.co/datasets/roman-bushuiev/GeMS/blob/main/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5) · [Published SSL checkpoint](https://huggingface.co/roman-bushuiev/DreaMS/tree/main)

## Run and scoring plan

1. Preflight the existing `mol_props` code in the cluster environment. `LabeledSpectraDataset.__len__` currently refers to `self.spectra`, while the HDF5 loader stores the dataset in `self.msdata`. Repair that entry point, fit scaling from the chosen train split in place of the baked-in MoNA/NIST20 bounds, and add explicit untouched-holdout scoring. Verify that both local checkpoints and the legacy published checkpoint load into the same model architecture.
2. Smoke-test a short training run and holdout output shape before queuing the three arms. Use the same spectrum preprocessing, supervised seed, batch size, learning rate, step budget, checkpoint selection rule, and evaluate all 11 targets on the same held-out records. The upstream example provides 100 peaks and a 3 × 10⁻⁵ learning rate as starting settings. Choose the shared budget after observing throughput.
3. Report MAE for each property in its original units, as in Fig. 4g. Report mean relative error for Bertz complexity over increasing minimum true-complexity thresholds as in Fig. 4f. Also report held-out sample counts for each threshold and a common normalized MAE as a summary across properties.
4. Keep the full held-out prediction table with sample identifiers, checkpoint provenance, fitted scaling statistics, and the exact shared split. Compare the MassSpecGym runs with one another. Use the published Fig. 4 values as context unless the paper's original evaluation split and protocol have been reproduced.

The 200k frequency-band evaluation and precursor-mass control precede fine-tuning. If time remains after fine-tuning, repeat both original intensity and intensity × rarity to 50k with a shared second training seed and the same data split and evaluation inputs.
