# SelectPFN reproduction status

This snapshot compares independent runs with the numerical entries in arXiv 2610.21950v1. Each link points to a file in the reproduction package.

**49 of 848 reported estimates agree at printed precision along with every associated uncertainty statistic.** 436 have a complete comparison. The table counts repeated estimates separately. Agreement after rounding does not prove that the underlying numbers or random draws are identical.

The [experiment checklist](../report/jobs.csv) contains 90 jobs. 52 are complete, 3 are partial and 35 have no records in the primary report. It includes 327,337 of 510,498 planned records. A record is a method and case, a numerical check or a task. These counts include the 114,000 generator checks.

## Comparison at three levels

| Unit | Printed agreement | Different | Partial | Missing | Reduced | Total |
|---|---:|---:|---:|---:|---:|---:|
| Point estimates | 55 | 381 | 16 | 396 | 0 | 848 |
| Performance entries including uncertainty | 89 | 649 | 22 | 573 | 0 | 1,333 |
| Counts and denominators | 59 | 26 | 5 | 42 | 0 | 132 |

The [comparison](../report/index.html) shows individual differences. The [group audit](metric_groups.csv) counts an estimate as fully matching only when every printed interval endpoint, standard error or seed standard deviation for that estimate also matches.

## Agreement at the reduced budget

[Explore 1,929 entries across schedules](../compare/index.html) or use the [combined CSV](../compare/results.csv). This includes the table cells, plot coordinates and text comparisons. Plot endpoints have separate rows.

The reduced panel supplies 848 of 848 table estimates. Of those, 36 agree at the published precision or meet the printed inequality. Among 834 estimates with every associated uncertainty entry available, 30 satisfy every printed comparison. These counts include duplicated rows and comparisons on smaller samples.

The [breakdown by table and training schedule](precision_by_schedule.csv) separates numerical agreement from full-scale agreement. Reports share control data and cannot be summed. Counts and the training distribution in Table 14 are excluded.

## Reproduction under the compute limit

The [budget notebook](../../docs/notebooks/SelectPFN_Budget.ipynb) keeps the original model dimensions, seeds, priors and maximum task sizes. Each run uses 5% of the updates and targets 16,000 feature cells per update. The case IDs were fixed before scoring. The [job ledger](../budget/report/panel_coverage.csv) records the evaluated subset, trained weights and arithmetic precision.

| Adapted panel | Finished jobs | Planned jobs | Recorded cases | Planned cases |
|---|---:|---:|---:|---:|
| Neural models | 44 | 44 | 28,936 | 28,936 |
| Comparisons | 42 | 42 | 18,906 | 18,906 |

Another 116,168 records from 4 full numerical checks appear in both reports. They are counted only once in the original experiment inventory.

The [table and figure comparison](../pdf/SelectPFN-comparison.pdf) pairs published and measured results. It includes all 20 table layouts and 190 of the 190 measured points requested across six figures. Missing values and thresholds beyond the test grid are marked separately.

The [training seed analysis](../budget/report/training_seeds.csv) counts datasets shared across fits once. It separates variability among the fits from the variation across simulation replicates.

The [comparison with the paper](../budget/report/index.html) retains original denominators. Partial or reduced results can therefore be complete for the adapted panel. The first table above only counts the original schedules and sample sizes.

The [panel estimates](../budget/report/panel_estimates.csv) include sample sizes and uncertainty where applicable.

The [paired contrasts](../budget/report/paired_effects.csv) use shared cases only. The first method is the numerator of each ratio or the minuend of each difference. The descriptive intervals resample datasets and omit variation across training runs.

## Testing the reduced models on all replicates

The [expanded evaluation](../extended/index.html) includes 42 of 44 neural evaluations at the paper’s original sample counts, covering 209,840 model–case pairs. The weights still come from reduced training. The sign check already has its full sample in the balanced panel when available.

The [sample-size check](panels/extended_results.csv) separates the initial observations from the added replicates. Both groups use identical model weights. The expanded sample includes the initial observations, so adding both counts would overstate the number of experiments. The comparison methods have their own sample counts.

## Checkpoints with matching inputs

The [checkpoint comparison](panels/checkpoint_pairs.csv) holds local inference settings and balanced cases fixed. It includes contrasts with the separate 4,000-update seed-zero fit and adjacent checkpoints from the original training run. [Evaluation inputs](panels/checkpoint_cases.csv) give sample counts, simulated training volume and weight hashes.

The [7,200-case main comparison](panels/full_main_grid.csv) shows the first 720, the additional 6,480 and the combined estimate for each method. [Paired intervals](panels/full_main_contrasts.csv) condition on the trained models.

The [ten disjoint main panels](panels/full_main_blocks.csv) each contain five replicates per setting. They show variation across equal-sized samples with the same fitted models. For paired rows the sign refers to the first method minus the second.

## Evaluation before the last training step

The [intermediate evaluation](../interim/index.html) uses the 36,662-step version of the main model trained with full-size batches. Its [grid summary](interim.csv) shows coverage by study and design. These scores stay outside the primary counts because the training plan requires 80,000 steps.

Only rows with the full evaluation sample appear below. The [intermediate comparison](../interim/comparison.csv) also reports partial results and the uncertainty estimates.

| Table | Study | Metric | Cases | Published | Step 36,662 |
|---:|---|---|---:|---:|---:|
| 1 | Main | Average precision | 7,200 | 0.754 | 0.781 |
| 1 | Main | False discovery proportion | 7,200 | 0.070 | 0.055 |
| 3 | Low dimensions | Average precision | 2,400 | 0.916 | 0.927 |
| 6 | Interaction | 50% detection threshold | 3,000 | 249 | 658 |
| 8 | Calibration | Expected calibration error | 10,000 | 0.0005 | 0.0035 |
| 8 | Calibration | Average precision | 10,000 | 0.691 | 0.669 |
| 12 | Known support | Average precision | 1,400 | 0.517 | 0.542 |
| 13 | Real response | RMSE ratio to TabPFN | 350 | 1.325 | 1.241 |

The [calibration audit](intermediate_calibration.json) recomputes the scores directly from the held-out probabilities. The [binning check](intermediate_calibration_bins.csv) varies the number of bins and the order of tied predictions.

## Verified training checkpoints

The columns give restored updates and scheduled updates. A dash means no checked export for that schedule. The [earlier pilot](../short/index.html) capped the size of training datasets at 400 rows and 100 predictors.

| Run | Paper schedule | Budget schedule | Earlier pilot | Verified evidence |
|---|---:|---:|---:|---|
| main-0 | 80,000 / 80,000 | 4,000 / 4,000 | — | [paper](colab-main-0-paper-80000.json) · [budget](models-budget.json) |
| main-1 | — | 4,000 / 4,000 | — | [budget](models-budget.json) |
| main-2 | — | 4,000 / 4,000 | — | [budget](models-budget.json) |
| large | — | 6,000 / 6,000 | — | [budget](models-budget.json) |
| ablation | — | 4,000 / 4,000 | — | [budget](models-budget.json) |
| omega-00-0 | — | 2,000 / 2,000 | 2,000 / 2,000 | [budget](models-budget.json) · [short](models-short.json) |
| omega-01-0 | — | 2,000 / 2,000 | 2,000 / 2,000 | [budget](models-budget.json) · [short](models-short.json) |
| omega-01-1 | — | 2,000 / 2,000 | 2,000 / 2,000 | [budget](models-budget.json) · [short](models-short.json) |
| omega-03-0 | — | 2,000 / 2,000 | — | [budget](models-budget.json) |
| omega-03-1 | — | 2,000 / 2,000 | — | [budget](models-budget.json) |
| omega-12-0 | — | 2,000 / 2,000 | — | [budget](models-budget.json) |
| omega-12-1 | — | 2,000 / 2,000 | — | [budget](models-budget.json) |
| omega-30-0 | — | 2,000 / 2,000 | 2,000 / 2,000 | [budget](models-budget.json) · [short](models-short.json) |
| omega-30-1 | — | 2,000 / 2,000 | 2,000 / 2,000 | [budget](models-budget.json) · [short](models-short.json) |
| knockoff | — | 3,000 / 3,000 | — | [budget](models-budget.json) |
| gp | — | 5,000 / 5,000 | 5,000 / 5,000 | [budget](models-budget.json) · [short](models-short.json) |
| gp-large | — | 4,000 / 4,000 | — | [budget](models-budget.json) |

The [additional GP experiment](studies-compact-gp-93584.json) has a checked checkpoint at 93,584 of 100,000 updates. It keeps the paper’s update counts and reduces the target batch size to 16,000 input cells. The results are separate from the 44 adapted evaluations.

## Continuing the main run with smaller batches

The [verified transfer](continuation-transfer.json) contains 48,811 of 80,000 updates, 7,177,887 simulated tasks and 16,841,942,081 input cells. The first 48,067 steps used the original batch target. Subsequent steps used a target of 16,000 cells. This optional continuation keeps the original optimizer and learning-rate schedule. It is excluded from the original and adapted totals.

Use the [optional Colab notebook](../colab/SelectPFN_Continue.ipynb) with its matching checkpoint file. Preview mode runs on a CPU.

The [GP comparison](panels/gp_schedules.csv) and [paired intervals](panels/gp_schedule_pairs.csv) include completed milestones only. An empty predicted mask can coincide with an empty exact median model.

The [training plan](../report/training_plan.csv) covers all schedules. The [training log](cuda_log.csv) gives per-interval model losses and cumulative counts for archived Colab training. The [model inventory](verified_models.csv) only includes verified exports.

## Exact agreement by metric

| Table | Row | Quantity | Published | Recomputed | Entries |
|---:|---|---|---:|---:|---:|
| 1 | bart | exact | 0.000 | 0.000 | 3 |
| 1 | enet | exact | 0.000 | 0.000 | 3 |
| 1 | lasso | exact | 0.000 | 0.000 | 3 |
| 1 | lassonet | exact | 0.000 | 0.000 | 3 |
| 1 | sparse | exact | 0.000 | 0.000 | 3 |
| 3 | bart | tpr | 1.000 | 1.000 | 3 |
| 4 | L10-800 | main-0_fnr | 0.05 | 0.05 | 1 |
| 6 | main-0 | det_1000 | 1.00 | 1.00 | 1 |
| 6 | main-0 | t50_12 | <56 | <56 | 1 |
| 8 | main-0 | within | 10 | 10 | 1 |
| 10 | big-exact-lasso | power_10 | 0.33 | 0.33 | 1 |
| 10 | big-exact-rf | power_20 | 0.29 | 0.29 | 1 |
| 10 | big-second-lasso | power_10 | 0.36 | 0.36 | 1 |
| 10 | small-exact-rf | power_10 | 0.02 | 0.02 | 1 |
| 10 | small-second-rf | power_10 | 0.05 | 0.05 | 1 |
| 12 | bart | fdp | 0.92 | 0.92 | 3 |
| 15 | main-0-vs-bart | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-dart | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-dc | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-enet | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-gpard | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-group | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-hsic | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-lasso | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-lassonet | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-mcp | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-scad | p | <1e-300 | <1e-300 | 1 |
| 15 | main-0-vs-sparse | p | <1e-300 | <1e-300 | 1 |
| 16 | D | group | 0.57 | 0.57 | 3 |
| 18 | A-100 | main-0_fnr | 0.35 | 0.35 | 1 |
| 18 | A-100 | main-0_fpr | 0.004 | 0.004 | 1 |
| 18 | A-800 | main-0_fnr | 0.00 | 0.00 | 1 |
| 18 | B-300 | main-0_exact | 0.51 | 0.51 | 1 |
| 18 | B-300 | main-0_fpr | 0.002 | 0.002 | 1 |
| 18 | B-800 | main-0_exact | 0.85 | 0.85 | 1 |
| 18 | B-800 | main-0_fnr | 0.02 | 0.02 | 1 |
| 18 | C-100 | main-0_exact | 0.00 | 0.00 | 1 |
| 18 | C-100 | main-0_fpr | 0.004 | 0.004 | 1 |
| 18 | C-300 | main-0_fpr | 0.004 | 0.004 | 1 |
| 18 | L-100 | main-0_fpr | 0.006 | 0.006 | 1 |
| 18 | L-300 | main-0_fnr | 0.01 | 0.01 | 1 |
| 18 | L-300 | main-0_fpr | 0.002 | 0.002 | 1 |
| 18 | L-800 | main-0_fnr | 0.00 | 0.00 | 1 |
| 18 | L-800 | main-0_fpr | 0.001 | 0.001 | 1 |
| 18 | L10-800 | main-0_fnr | 0.05 | 0.05 | 1 |
| 18 | L10-800 | main-0_fpr | 0.004 | 0.004 | 1 |
| 19 | C-800 | ols | 1.785 | 1.785 | 1 |
| 19 | L10-300 | ols | 1.019 | 1.019 | 1 |
| 20 | main-0-vs-lasso | p | <1e-300 | <1e-300 | 1 |

## Coverage by table

| Table | All estimates | Complete | All statistics agree | Point estimates agree |
|---:|---:|---:|---:|---:|
| 1 | 63 | 56 | 5 | 5 |
| 2 | 42 | 0 | 0 | 0 |
| 3 | 61 | 49 | 1 | 2 |
| 4 | 24 | 12 | 1 | 1 |
| 5 | 10 | 5 | 0 | 0 |
| 6 | 70 | 5 | 2 | 2 |
| 7 | 22 | 7 | 0 | 0 |
| 8 | 8 | 4 | 1 | 1 |
| 9 | 12 | 2 | 0 | 0 |
| 10 | 48 | 32 | 5 | 5 |
| 11 | 20 | 5 | 0 | 0 |
| 12 | 53 | 47 | 1 | 1 |
| 13 | 32 | 28 | 0 | 0 |
| 15 | 81 | 24 | 12 | 12 |
| 16 | 28 | 20 | 1 | 5 |
| 17 | 52 | 26 | 0 | 0 |
| 18 | 108 | 54 | 17 | 17 |
| 19 | 90 | 54 | 2 | 2 |
| 20 | 24 | 6 | 1 | 2 |

Table 14 specifies the task distribution. Its constants define the experiment and are not performance estimates.

## Replay

The [manifest](record_manifest.json) identifies the raw record archive by SHA-256 `ca1a8ae7cd7fdd634e93d19d745532a31bd2ce0037b3d84f42300fb9ab43d95d`. The [replay check](replayed_records.json) verifies the regenerated comparisons. The [methods](../../METHODOLOGY.md) identify missing inputs and documented assumptions. The paper's original seed hash and design D weights remain unresolved.
