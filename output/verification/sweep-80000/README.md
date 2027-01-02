# SelectPFN · Interaction detection


### Table 6 · Interaction detection by the standard model at 80,000 steps

This row covers 3,000 reconstructed datasets, with 100 repetitions of each of the 30 configurations. The total includes the first 20 repetitions per configuration. Here I examine x₃ and x₄ in the sinusoidal term. The table distinguishes the number of datasets where the model selects both variables from the fraction of individual detections out of 200 possible.

| Rows | SNR | Neither | One only | Both | Detections | Rate | Paper |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 5 | 3 | 3 | 94 | 191 / 200 | 0.955 | 0.97 |
| 1,000 | 20 | 0 | 0 | 100 | 200 / 200 | 1.000 | 1.00 |

Mean AUPRC is **0.9202** here and 0.905 in the paper. The information threshold at which the fitted detection probability reaches 50% is **197.6** [186.9, 208.3], compared with 249 [236, 262]. Each resample keeps both variables from a dataset together. For the product x₁x₂, the thresholds are `<56` in my calculations and `<56` in the paper.

The [counts by configuration](standard_sweep.csv) let readers reconstruct each rate. Changing the interaction weight ω requires separate training runs.

The [unrounded results](comparison.csv) use the weights of the [standard model trained on Colab](../colab-main-0-paper-80000.json). I fit a logistic regression against the logarithm of the information index. A second calculation using the 30 pooled configurations checks the detection threshold. The intervals use 2,000 resamples. The data come from an independent simulation, and the index uses the theoretical variances described in the [protocol](../../../METHODOLOGY.md).
