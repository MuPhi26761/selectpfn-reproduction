# Table 9 · The first 720 comparisons with TabPFN

On the simulations, the model at 80,000 steps has **4.85%** lower prediction error than TabPFN. The paper reports a reduction of 5.4%. The repetition counts differ. These results remain preliminary.

| Evaluation | Datasets | Repetitions | RMSE / TabPFN and 95% interval | Ratios > 1.05 | Maximum |
|---|---:|---:|---:|---:|---:|
| Reduced standard at 4,000 steps | 720 | 5 | 1.1915 [1.1653, 1.2191] | 116 / 144 | 1.5977 |
| Final standard, first repetition | 144 | 1 | 0.9468 [0.9328, 0.9593] | 4 / 144 | 1.0596 |
| Final standard, five repetitions | 720 | 5 | 0.9515 [0.9418, 0.9606] | 0 / 144 | 1.0353 |
| Paper, standard | 7,200 | 50 | 0.946 [0.936, 0.955] | 0 / 144 | 1.039 |

Both methods use the same test set within each configuration. I average each method’s errors over repetitions before dividing the two means. The overall ratio is the geometric mean of the 144 ratios. The intervals come from 2,000 resamples of configurations. The 720 datasets include the first 144.

| Design | Configurations where the final standard model predicts better | RMSE / TabPFN | Maximum |
|---|---:|---:|---:|
| A | 24 / 36 | 0.9844 | 1.0353 |
| B | 31 / 36 | 0.9538 | 1.0174 |
| C | 36 / 36 | 0.8955 | 0.9971 |
| D | 32 / 36 | 0.9750 | 1.0145 |

The final standard model has lower error in **123 of 144 configurations**. In the other 21, the increase is at most 3.53%. These counts use the means over five repetitions. The comparison on observed responses from the [four OpenML sources](../openml-80000/README.md) favors TabPFN.

The [six metrics](table9_estimates.csv) retain the values before rounding. The [configuration details](table9_settings.csv) let readers [group the results](groups.csv) by design, sample size, number of predictors, correlation or signal-to-noise ratio. Run `python -m scripts.prediction_groups` to check the totals and recompute the groups.
