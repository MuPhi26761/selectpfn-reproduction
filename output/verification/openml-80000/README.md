# SelectPFN · Results on four OpenML datasets

The [standard model with seed 0](../colab-main-0-paper-80000.json) completed 80,000 updates on Colab. Both tests use the same four data sources. The first retains the real predictors and simulates the response. The second also retains the observed response.

## Table 12 · Recovering the active variables

| Metric | Datasets | This reproduction | Paper |
|---|---:|---:|---:|
| Mean AUPRC | 1,400 | 0.5658 | 0.517 |
| False discovery proportion | 1,400 | 0.2435 | 0.21 |
| AUPRC on superconduct | 400 | 0.5408 | 0.490 |
| AUPRC on us_crime | 400 | 0.6570 | 0.613 |
| AUPRC on tecator | 200 | 0.7441 | 0.694 |
| AUPRC on topo_2_1 | 400 | 0.4104 | 0.361 |

In my simulations, ranking variables by their inclusion probabilities gives a higher mean AUPRC on each of the four sources. Selecting variables with a probability above 0.5 also gives a higher false discovery proportion. The two metrics answer different questions.

## Table 13 · Predicting the observed response

I add copies of columns with their rows shuffled. I count the share of copies as zero for empty selections. The relevant variables among the original columns remain unknown.

| Metric across 350 splits | This reproduction | Paper |
|---|---:|---:|
| Mean number of selected variables | 2.2114 | 1.6 |
| Mean number of selected copies | 0.2029 | 0.31 |
| Share of copies among selected variables | 0.0912 | 0.116 |
| Prediction error ratio | 1.2270 | 1.325 |

### Table 13 · On which datasets are predictions more accurate?

I tested each model on the same 350 splits of four OpenML datasets. For the 118 earlier TabPFN results without test fingerprints, a second evaluation reproduced the same errors and let me verify the held-out observations. I count each split once. Each prediction averages 64 draws. Selection at a threshold of 0.5 can be empty even when this average uses several predictors.

| Model | Steps | Lower RMSE than TabPFN | Empty selection | RMSE / TabPFN and 95% interval |
|---|---:|---:|---:|---:|
| Reduced standard | 4,000 | 67 / 350 | 119 / 350 | 1.3859 [1.3071, 1.4719] |
| Reduced large | 6,000 | 63 / 350 | 112 / 350 | 1.3421 [1.2775, 1.4173] |
| Intermediate standard | 36,662 | 60 / 350 | 86 / 350 | 1.2411 [1.1965, 1.2871] |
| Final standard | 80,000 | 66 / 350 | 48 / 350 | 1.2270 [1.1825, 1.2738] |

| Dataset | Splits | 4,000 steps | 6,000 steps | 36,662 steps | 80,000 steps |
|---|---:|---:|---:|---:|---:|
| superconduct | 100 | 1.3140 | 1.2766 | 1.2171 | 1.1776 |
| tecator | 50 | 5.0918 | 4.1844 | 2.7829 | 2.8164 |
| topo_2_1 | 100 | 1.0007 | 0.9977 | 1.0135 | 1.0065 |
| us_crime | 100 | 1.0562 | 1.0751 | 1.0349 | 1.0287 |

The columns give the error ratio for each source. The [dataset-level results](response_pairs.csv) include errors, the number of selected variables and the variables added by permutation. Splits from the same source overlap. The intervals describe the tested splits with the weights held fixed.

### What changed on OpenML over the last training steps?

I evaluated the weights for seed 0 at 36,662 and 80,000 steps on the same data and splits. The “Change” column subtracts the intermediate value from the final one. For RMSE, it gives the geometric mean of the error ratios. A ratio below 1 means the error was lower at the end of training.

| Table | Metric | Cases | Change and 95% interval | Decreases | Ties | Increases |
|---:|---|---:|---:|---:|---:|---:|
| 12 | AUPRC | 1,400 | 0.0238 [0.0203, 0.0273] | 474 | 38 | 888 |
| 12 | False discovery proportion | 1,400 | -0.0258 [-0.0385, -0.0133] | 353 | 809 | 238 |
| 13 | Share of permuted copies among selections | 350 | 0.0562 [0.0339, 0.0785] | 8 | 298 | 44 |
| 13 | Final / intermediate RMSE | 350 | 0.9887 [0.9843, 0.9935] | 240 | 0 | 110 |

The [changes by dataset](openml_changes.csv) use 2,000 paired resamples. The intervals describe these splits for a single training run. Higher AUPRC means better ranking. A lower share of permuted copies can also reflect more frequent empty selections.

The [unrounded results and their intervals](comparison.csv) show the differences from both tables in the paper. The [simulation protocol](../../../METHODOLOGY.md) describes the assumptions I used in the reconstruction.
