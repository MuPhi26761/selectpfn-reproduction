# Checks on the differences from the paper

I used the saved predictions to investigate why some estimates differ from the paper.
The [experiment guide](../../EXPERIENCES.md) gives my interpretation.
The [offline instructions](../../docs/REPRODUCTION_LOG.md#replay-the-released-measurements-offline) rebuild these tables in a separate directory.

## Tables

| Files | Unit and interpretation |
|---|---|
| [Coverage](coverage.csv) | One row per paper table. An estimate counts as a match only when its associated statistics also agree at printed precision. |
| [Ranking and selection](integration.csv) | Counts of exact sets, omissions and extra selections. I also compare average precision with trapezoidal area. |
| [Training](training.csv) and [baselines](controls.csv) | Paired differences in AUPRC on the same datasets, with and without design D. |
| [Contributions by design](localization.csv) | Each design receives one quarter of the total weight. The bounds reflect rounding of published results. |
| [Generator inputs](generator_features.csv) and [networks](generator_summary.csv) | Eight active inputs per response network. Seed 0 is the original draw. |
| [Associations](generator_associations.csv) and [selection rates](visibility.csv) | Relationships between signal strength and selection across the 64 alternative networks. |
| [Recovery](support.csv) and [group means](support_groups.csv) | Table 18 counts by design and sample size. Each cell has 540 cases. |
| [Simulation prediction](prediction.csv) | Table 19 errors from averaging over subsets, supplying the true predictors and fitting least squares. |
| [OpenML prediction](real_prediction.csv) | Each source’s contribution to the log RMSE ratio and the ratio after removing that source. |
| [Interactions](interactions.csv) | Detections among two targets per case. Rows with `n = snr = 0` pool all 30 settings. |
| [Posterior errors](gp_errors.csv) | I flag a task as near the cutoff if any exact inclusion probability lies strictly between 0.4 and 0.6. |
| [Calibration](calibration.csv) | I change one distribution at a time while holding the predicted probabilities fixed. |
| [Knockoffs](knockoffs.csv) | Power equals the share of nonempty selections times mean power among those selections. |

## Saved inputs

The [input manifest](inputs/manifest.json) identifies the files read by [gap_analysis.py](../../scripts/gap_analysis.py).
I retained enough information to check each calculation without loading a model.

- [Ranking blocks](inputs/rank_blocks.csv) store the number of higher scores, the number tied and the active count in each tie.
- [Generator hits](inputs/generator_hits.csv) preserve the original order of the eight active inputs before random placement.
- [Interaction cases](inputs/sweep_cases.csv) store detections and rank bounds. A tie at rank six can change which variables enter the top six.
- [Gaussian process tasks](inputs/gp_tasks.csv) compare the network’s decisions with enumeration of all subsets.
- [Calibration scores](inputs/calibration_scores.csv) group active and total counts by score. Each partition covers the same observations.

## Interpretation

I used the [published rounding bounds](../../reference/implied_auprc.csv) to calculate a range for each design’s contribution.
These ranges express rounding uncertainty. They have no sampling confidence level.

For design D, I compared the two most and two least linearly associated inputs within each alternative network.
I estimated squared correlations using two scrambled Sobol samples of 32,768 draws each.
For the interval I resampled whole networks, keeping the predictor and the benchmark cases fixed.

The [extractor](../../scripts/gap_extract.py) documents how I built the inputs from the case archive and the additional 1% interaction run.
The main paper comparison still uses the original generator, integration rule and selection threshold.
