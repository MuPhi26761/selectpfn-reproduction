# Evidence for the SelectPFN discrepancy analysis

These are follow-up analyses of [Luo, SelectPFN v1](https://arxiv.org/abs/2610.21950v1) and our independently simulated results. The frozen [original ledger](../../output/report/comparison.csv) and [smaller runs](../../output/extended/comparison.csv) retain their initial generators, evaluation rules and estimates. None of the follow-up calculations is scored as an additional replication.

## Recompute from the public repository

Use the project's Python environment from the repository root. The following commands need no checkpoints, download, Colab account or training job.

```sh
python -m scripts.gap_analysis --out tmp/gap-replay
python -m pytest -q tests/test_gap_analysis.py
```

[The analysis](../../scripts/gap_analysis.py) reads the [frozen counts and ranks](inputs/manifest.json), the paper targets in `reference/`, and published measurement summaries under `output/`. The default output directory is `analysis/gaps/`. A different directory keeps a separate replay. Numerical results are written with 12 significant digits. Minor floating-point variation is possible across numerical libraries.

The [optional extractor](../../scripts/gap_extract.py) documents the reduction from the original measurements. It verifies the SHA-256 digests of the December archive and a separate, complete 1% interaction evaluation recorded just after that archive closed. The latter is included here for all 3,000 test cases. The primary ledger and its records ZIP stay unchanged. With both original files available, use `python -m scripts.gap_extract --archive PATH_TO_RECORDS --extra PATH_TO_OMEGA_01_JSONL --dest tmp/gap-inputs`. Those large files are optional for the public replay.

## What each calculation measures

| Question | Outputs | Sampling unit and interpretation |
|---|---|---|
| Which results are comparable? | [Coverage](coverage.csv) | One statistic, including any interval endpoints or standard errors. Partial and reduced results do not count as complete. Tables 2 and 4 repeat part of Tables 15 and 18. Table 14 specifies a generator. |
| Where is the AUPRC difference? | [By design](localization.csv), [training contrast](training.csv), [comparators](controls.csv) | Each design has weight ¼. The cross-paper rounding envelope and the comparison between our two fits are separate calculations. `ABC` is a sensitivity analysis dropping D in both arms. |
| Ranking or selection? | [Integration and errors](integration.csv) | For Tables 1, 3 and 12, calculate precision at each positive recall jump, or integrate linearly between successive points, then average per dataset. Ties enter together. The original decision rule is strictly above 0.5. |
| What changes when the response generator changes? | [Eight inputs](generator_features.csv), [65 generators](generator_summary.csv), [rank associations](generator_associations.csv), [paired selection rates](visibility.csv) | Fixed final SelectPFN weights. The primary response network has seed 0. All summaries across alternatives exclude it. Each alternative supplies 72 main cases, including 24 independent-input cases. |
| Where do exact recovery and prediction differ? | [Support cells](support.csv), [averaged cells](support_groups.csv), [prediction](prediction.csv) | Table 18 uses 30 replicates and Table 1 uses 50. For Table 19, the ratio of reproduced to printed BMA errors equals the corresponding ratio with true inputs supplied times the residual ratio. Published means are rounded. |
| How can high rankings coexist with low detection? | [Interaction study](interactions.csv) | Each of 30 settings has 100 datasets per model. The row with n and SNR equal to zero pools all settings. Top-six limits resolve ties pessimistically and optimistically. The true support size is six. This diagnosis never replaces the probability threshold. |
| Where do GP predictions disagree? | [GP errors](gp_errors.csv) | A near-tie task has at least one exact inclusion probability strictly within 0.1 of 0.5. Agreement is against the enumerated decision set. |
| Does test composition affect the pooled ranking? | [Calibration](calibration.csv) | Reweight one margin at a time to Table 17 pair counts or to the class totals recovered from Figure 4. Recompute pooled AP with tied probabilities grouped across strata. The alternatives are not additive or official estimates. |
| Why is power low? | [Knockoffs](knockoffs.csv) | Mean power is the fraction with a nonempty selection times mean power in those cases. The same identity holds for FDR with conditional false discovery proportion. |
| Which real dataset drives the prediction loss? | [Source contributions](real_prediction.csv) | For Table 13, weight each source’s log RMSE ratio by its share of splits. Deleting a source renormalizes the remaining weights. These are within-reconstruction contributions, not estimates of which source explains the difference from the paper. |

### How to read the input files

- [Ranking blocks](inputs/rank_blocks.csv) contain one row per case and fit. Each triple gives the number of strictly higher scores, the size of the tied group and its active count. Only score levels with at least one active variable change recall. A perfect ranking places every active score strictly above every inactive score. The final and prototype main grids match on dataset identifier, training fingerprint, active positions and simulation seed.
- [Selection counts by generating input](inputs/generator_hits.csv) preserve the original order of the eight active inputs, before random placement in the observed matrix. Each row aggregates two repetitions, three dimensions and two signal-to-noise ratios at fixed sample size and dependence. The first two support repetitions at 100 and 300 rows overlap the main study and are counted once. [Previous checks](../../scripts/weight_draws.py) establish matched covariates, active sets and standardized errors.
- [Sweep cases](inputs/sweep_cases.csv) store the number of true interaction detections, total assigned probability, top-six membership bounds, rank location of missed variables and the number of false positives. Pair members stay together within a dataset. The 1% variant used an L4, the 0% and 30% variants used Apple hardware. All three are seed 0 with 40,000 updates and 16,000 target cells. The separate standard used 80,000 updates with 350,000 target cells.
- [GP tasks](inputs/gp_tasks.csv) summarize exact and predicted median probability models. The exact probabilities use sums over subsets. Float64 normalization can exceed unity by at most 5.1 × 10⁻¹⁴ in the frozen archive. The extractor checks a tolerance of 10⁻¹² and leaves saved values unchanged.
- [Calibration histograms](inputs/calibration_scores.csv) give positive and total counts at each score within each observable stratum. Each pair is counted once per partition. The three partitions must never be added together.

### Assumptions of the new diagnostics

The [design-by-design rounding calculation](../../scripts/design_contributions.py) uses the printed means and feasible joint bounds from [Tables 1, 3, 5, 15, 16 and 20](../../reference/implied_auprc.csv). Dividing a design’s weighted gap by the total gap using all endpoint combinations yields conservative outer bounds. They are not confidence intervals. The paper’s per-design Table 1 figures have lower precision than its overall mean. For Table 18 we also constrain rounded proportions to attainable counts.

For each of 65 fixed networks, the probe evaluates the noise-free function on two independently scrambled Sobol samples of 32,768 independent standard normal vectors, with seeds 4151 and 4152. The same vectors are used for each network. The first eight coordinates form the input, and the next eight supply independent replacements for the total-effect diagnostic. An earlier exploratory calculation used 16,384 points and seed 4150. The published analysis uses the two fresh scrambles. The response function is [the same one used for D](../../selectpfn/data.py).

For each input we average its squared correlation with the signal across the two scrambles. The minimum over eight inputs describes how visible the least linearly associated input is. The separate total effect uses the mean squared signal change under single-coordinate replacement divided by twice the signal variance. The count below 1% squared correlation is descriptive and was chosen after inspection. The strongest and weakest pairs use the continuous ranking without that cutoff. Selection frequencies come from archived model decisions. The percentile interval uses 2,000 resamples of the 64 entire alternative networks, with seed 261021950. It conditions on the fitted model and the same benchmark cases. The association statistics are exploratory. They do not identify the author's generator or provide a causal explanation for the full gap.

For the test-composition check, each recorded pair in stratum g receives weight equal to the published pair count divided by our pair count in g. For the prevalence-only check, the two weights are the corresponding ratios for active and inactive pairs. The AP calculation groups identical scores and uses cumulative weighted precision times the increase in weighted recall. It leaves all model probabilities fixed. The publication does not fully specify the implementation of the PR integral, so comparison with the trapezoidal area is a sensitivity calculation.

The model and generator specifications, reserve controls, exact posterior diagnostics and baseline settings are documented in [METHODOLOGY.md](../../METHODOLOGY.md).
