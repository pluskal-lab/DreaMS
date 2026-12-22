# Method C · Adaptive masking in DreaMS

## Research question

Can changing which fragment peaks are masked during DreaMS pretraining improve reconstruction of underrepresented m/z bins, and do any gains carry over to molecular similarity in the learned embeddings?

## Methods

### Data and matched pretraining

We pretrained five DreaMS models from the same seeded random initialization on GeMS-A10. A fixed random row split with seed 3402 assigned 23,282,359 spectra to training and 235,175 to validation. Retention-order pairs came from the same source file and stayed within the same split. Each spectrum retained its 60 most intense fragment peaks, with intensities expressed relative to the base peak, zero padding, and a precursor token. Training applied a random m/z shift of up to 50 Da with probability 0.2. Rarity and error lookups used the m/z values before this shift.

The five runs shared the DreaMS architecture and optimizer settings. Each ran 50,000 optimizer steps on one A100 with batch size 16, seed 3402, and 32-bit precision. The encoder had seven transformer layers, eight attention heads, a 1,024-dimensional hidden representation, and Graphormer-style m/z difference features. The objective combined focal loss for 0.05 Da masked-m/z classification (γ = 5) and retention-order prediction with weights 0.8 and 0.2, respectively. We used Adam with zero weight decay, a peak learning rate of 0.0001 after 5,000 warmup steps, and inverse-square-root decay afterward. The worker saved a resumable checkpoint every 5,000 steps and retained the latest. The step budget covered about 3.4% of one epoch at this batch size.

### Masking policies

Every arm masked 30% of eligible fragment peaks per spectrum, rounded to the nearest integer and with a minimum target of two. Padding, the precursor, and peaks with base-peak relative intensity were excluded. Sampling used the weights below and drew peaks without replacement when there were more eligible peaks than the target.

| Condition | Sampling weight for a peak of relative intensity I in bin b |
|---|---|
| Original intensity | I |
| Uniform control | 1 |
| Intensity × rarity | I × rarity weight of bin b |
| Frequency only | Rarity weight of bin b |
| Error-weighted | I × recent error weight of bin b after warmup |

For the two rarity policies, we counted retained fragment peaks in 1 Da bins from 1,000,000 evenly spaced training rows. We excluded validation rows, padding, and precursor tokens from that table. The unnormalized weight for a bin with count c was (c + 1) raised to −0.5. We divided each weight by the median unnormalized weight over observed bins and capped it at 10. The comparison between original intensity and intensity × rarity tests adding rarity on top of intensity. The comparison between uniform and frequency only tests adding rarity when all eligible peaks start with equal weight.

For error weighting, the first 5,000 steps used the original intensity rule while recording exact-bin misses among masked training peaks. Misses and observations from both spectra in each training pair were accumulated in unshifted 1 Da bins. After warmup, the weights were refreshed every 500 steps. At a refresh, prior cumulative counts and misses were multiplied by 0.9 before adding the latest window. Each bin's miss rate was shrunk toward the global miss rate with 50 prior observations. We divided the smoothed bin rate by the global rate and clipped the ratio to [0.5, 2.0]. The checkpoint saved the active weights and both cumulative and pending counts.

### Masked-peak evaluation

We evaluated every validation row with the same deterministic uniform masks and no m/z shift. Accuracy was the fraction of masked peaks for which the highest-scoring predicted 0.05 Da class matched the target class. The five evaluations each covered 3,193,137 masked peaks, comprising 23,031 rare and 3,170,106 common peaks. A peak was rare if its 1 Da bin had no more than 2,579 counts in the training frequency table, the median among observed bins. Rare peaks were 0.721% of the evaluation masks.

### Frozen embedding evaluation

We used the released MassSpecGym Murcko-histogram validation fold and selected protonated spectra, one seeded representative per molecular connectivity. We computed binary Morgan fingerprints with radius 2 and 4,096 bits using RDKit 2023.09.6. From 3,000 candidate molecules we sampled 5,000 distinct pairs, balancing the target similarities as evenly as available pairs allowed across 0.025-wide Morgan Tanimoto bins. The selected pairs involved 2,432 spectra. Every checkpoint was verified at global step 50,000 and used the same saved pair manifest.

We ran the frozen encoder on the unmasked spectra with the same top-60 preprocessing and extracted its final precursor-token representation. We computed Pearson r between molecular Morgan Tanimoto and embedding cosine similarity, and between Tanimoto and inverse Euclidean distance. This follows the metric and similarity-stratified pair sampling of the DreaMS pretraining ablation, with MassSpecGym as the labeled benchmark. The reported intervals are 2.5th and 97.5th percentiles from 1,000 bootstrap resamples of the selected pairs. [DreaMS Extended Data Fig. 3](https://www.nature.com/articles/s41587-025-02663-3.pdf#page=24) · [MassSpecGym Murcko-histogram HDF5](https://huggingface.co/datasets/roman-bushuiev/GeMS/blob/main/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5)

## Results

### Masked-peak reconstruction

| Training mask | Overall correct | Overall accuracy | Rare correct | Rare accuracy | Common correct | Common accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Original intensity | 236,938 | **7.420%** | 172 | 0.747% | 236,766 | **7.469%** |
| Uniform | 233,418 | 7.310% | 80 | 0.347% | 233,338 | 7.361% |
| Intensity × rarity | 213,768 | 6.695% | 510 | 2.214% | 213,258 | 6.727% |
| Frequency only | 181,393 | 5.681% | 607 | **2.636%** | 180,786 | 5.703% |
| Error-weighted | 236,185 | 7.397% | 187 | 0.812% | 235,998 | 7.444% |

Intensity × rarity improved rare-bin accuracy by 1.468 percentage points over original intensity and reduced overall accuracy by 0.726 points. Frequency only improved rare-bin accuracy by 2.288 points over uniform and reduced overall accuracy by 1.629 points. Error weighting gained 15 correct rare predictions and lost 753 correct predictions overall relative to original intensity.

### Frozen embedding similarity

| Training mask | Cosine Pearson r | Pair-bootstrap 95% interval | Inverse Euclidean Pearson r | Pair-bootstrap 95% interval |
|---|---:|---:|---:|---:|
| Original intensity | 0.65322 | [0.63739, 0.66936] | 0.44865 | [0.40022, 0.50829] |
| Uniform | 0.55114 | [0.53121, 0.57110] | 0.40203 | [0.36342, 0.44719] |
| Intensity × rarity | **0.66321** | [0.64783, 0.67942] | **0.46355** | [0.42590, 0.50289] |
| Frequency only | 0.54094 | [0.51893, 0.56149] | 0.36460 | [0.33308, 0.40378] |
| Error-weighted | 0.60062 | [0.58406, 0.61861] | 0.40825 | [0.36319, 0.45933] |

Intensity × rarity had the highest observed embedding agreement with molecular similarity, with a cosine Pearson r advantage of 0.0100 and an inverse Euclidean advantage of 0.0149 over original intensity. Frequency only reconstructed the rarest group best but had the lowest correlations. Error weighting was close to original intensity on overall reconstruction and scored lower on both embedding measures.

### Interpretation and limitations

The clearest result is a rare-versus-common reconstruction trade-off. The comparison with uniform isolates the contribution of frequency weights among samplers without intensity weighting. Intensity × rarity gave a smaller rare-bin gain than frequency only and performed better on both embedding measures. The small embedding lead over original intensity is descriptive. The primary comparison used one seed, and the pair-bootstrap intervals summarize resampling of a single benchmark where molecules recur across pairs. The GeMS holdout is a row split, and molecular or spectral overlap between GeMS-A10 and MassSpecGym remains unverified. Performance after a full epoch remains open.

## Matched extension to 200,000 steps

We resumed the original intensity and intensity × rarity checkpoints from step 50,000, restoring the model, optimizer, and learning-rate scheduler in a separate experiment. Each arm took another 150,000 steps with its original masking policy and configuration. Both evaluation routines verified the final checkpoint step. The peak evaluation used the same GeMS split, rarity cutoff, and uniform masking protocol, with the same counts of 3,193,137 total and 23,031 rare peaks. The embedding manifest SHA-256 matched the 50k evaluation, so all correlations below use the same 5,000 pairs.

| Step | Training mask | Overall peak accuracy | Rare-peak accuracy | Common-peak accuracy | Cosine Pearson r | Inverse Euclidean Pearson r |
|---:|---|---:|---:|---:|---:|---:|
| 50,000 | Original intensity | 7.420% | 0.747% | 7.469% | 0.65322 | 0.44865 |
| 50,000 | Intensity × rarity | 6.695% | 2.214% | 6.727% | 0.66321 | 0.46355 |
| 200,000 | Original intensity | 11.161% | 2.501% | 11.224% | 0.63983 | 0.43395 |
| 200,000 | Intensity × rarity | 10.369% | 5.358% | 10.406% | 0.67310 | 0.51036 |

At 200k, intensity × rarity correctly reconstructed 1,234 rare peaks compared with 576 for original intensity. The rare accuracy advantage grew from 1.468 to 2.857 percentage points, while the overall accuracy gap moved from −0.726 to −0.791 points. Both arms improved overall reconstruction as training progressed.

The cosine correlation advantage grew from 0.0100 to 0.0333 and the inverse Euclidean advantage from 0.0149 to 0.0764. The intensity × rarity cosine score increased by 0.0099 between the checkpoints, while original intensity decreased by 0.0134. At 200k, the cosine pair-bootstrap intervals were [0.62517, 0.65615] for original intensity and [0.65744, 0.68849] for intensity × rarity. The inverse Euclidean intervals were [0.38917, 0.48135] and [0.47951, 0.54204], respectively. These are within-checkpoint pair-resampling intervals. The training trajectory uses a single seed and tests the two selected arms. [Exact 200k outputs](results_200k.json)

## Separate continuation experiment

The earlier two-arm experiment continued training for 1,000 steps from the authors' published self-supervised checkpoint with a fresh optimizer. The full evaluation used the same fixed GeMS validation split, deterministic uniform masks, and frequency cutoff as the scratch comparison. Every checkpoint was scored on 3,193,137 masked peaks, including 23,031 rare peaks.

| Checkpoint | Overall correct | Overall accuracy | Rare correct | Rare accuracy | Common correct | Common accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Published starting checkpoint | 554,370 | **17.361%** | 2,237 | 9.713% | 552,133 | **17.417%** |
| Continued original intensity | 551,107 | 17.259% | 2,143 | 9.305% | 548,964 | 17.317% |
| Continued intensity × rarity | 542,390 | 16.986% | 2,613 | **11.346%** | 539,777 | 17.027% |

Compared with continued original intensity, continuing with rarity weighting recovered 470 additional rare peaks (+2.041 percentage points) and reduced overall accuracy by 0.273 points. The rare-bin gain over the published starting checkpoint was 1.633 points, alongside a 0.375-point drop overall. The preliminary first-100-batch evaluation had suggested a small overall gain over continued intensity. The full split showed an overall loss. The full evaluation is the basis for the report comparison. The published model previously trained on GeMS-A10, so this row split measures holdout from the continuation stage. [Exact continuation outputs](results_continuation_full.json)

## Follow-ups and reproducibility

- The [machine-readable results](results_50k.json) preserve the metrics and protocol from all five masked-peak reports and both embedding reports. Archive paths use the project-root variable. The latter include exact intervals, benchmark protocol, bin counts, and the common manifest hash.
- The [research handoff](HANDOFF.md) records the experiment stages, wall times, and checkpoint locations. The [training configuration](../../cluster_continued/scratch_50k_config.sh), [worker](../../cluster_continued/run_worker.sh), and [embedding evaluator](../../cluster_continued/benchmark_embeddings.py) provide implementation details. Tufts scratch holds the checkpoints, split, rarity table, and pair manifest.
- The five matched 50k runs are the primary comparison. The complete 1,000-step continuation evaluation is a secondary result with a different initialization and training budget.
- The completed 200k comparison is a two-arm follow-up to the primary five-arm 50k table. The [200k launcher](../../cluster_continued/submit_scratch_200k.sh) records the configuration.
- The [precursor-mass control](results_200k_precursor_mass_control.json) scores both 200k models and a mass-only baseline on all pairs and the closest 1,250 pairs. The cosine ranking reverses on that subset. [Frequency-band outputs](results_200k_frequency_bands_intens_p.json) for original intensity and [rarity](results_200k_frequency_bands_rarity.json) have matched denominators and sum to the original totals.
- The MassSpecGym 11-property comparison used 25,000 updates and 45,185 held-out spectra. Mean normalized MAE was 0.068249 for [original intensity](results_properties_intens_p.json), 0.068467 for [rarity](results_properties_rarity.json), and 0.068193 for the [published SSL reference](results_properties_published.json). This is a single-seed comparison on an adaptation of the original paper's task, not the paper's original benchmark.
- A second 50k seed trained both main arms. Its [embedding output](results_50k_seed3403_embeddings.json) and [rarity reconstruction output](results_50k_seed3403_rarity.json) are archived. The matching intensity reconstruction retry was not verified at the last handoff, so that reconstruction comparison remains incomplete.
- The [reproduction guide](../../REPRODUCIBILITY.md) lists the setup, inputs, workflow and artifacts not included in Git.
