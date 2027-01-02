# What can the Holm bounds establish?

Tables 15 and 20 apply Holm’s correction to 27 and 8 comparisons, respectively. For the standard model at 80,000 steps, I have twelve complete tests on [7,200 datasets](../main-80000/standard_pairs.csv) and three on [2,400 datasets](../low-80000/standard_pairs.csv). I allow the remaining p-values to take any value between 0 and 1.

The bounds guarantee that **13 displayed results match** the paper and **2 differ**. The unadjusted tests are incomplete for 2 comparisons. Both families remain incomplete. I exclude these deductions from the count of fully reproduced experimental results.

The bounds are on a base-ten logarithmic scale. An upper bound of −310 means that the adjusted p-value cannot exceed 10⁻³¹⁰. I round the bounds only after comparing them with the published thresholds.

| Table | Standard model versus | Paper | Lower bound | Upper bound | Conclusion |
|---:|---|---:|---:|---:|---|
| 15 | bart | `<1e-300` | -989.47 | -988.27 | Same display |
| 15 | dart | `<1e-300` | -1000.17 | -999.39 | Same display |
| 15 | dc | `<1e-300` | -1112.52 | -1112.06 | Same display |
| 15 | enet | `<1e-300` | -1007.20 | -1006.66 | Same display |
| 15 | gpard | `<1e-300` | -1006.66 | -1006.06 | Same display |
| 15 | group | `<1e-300` | -1133.41 | -1133.04 | Same display |
| 15 | hsic | `<1e-300` | -1123.00 | -1122.58 | Same display |
| 15 | lasso | `<1e-300` | -1005.85 | -1005.17 | Same display |
| 15 | lassonet | `<1e-300` | -1124.48 | -1124.08 | Same display |
| 15 | mcp | `<1e-300` | -1047.30 | -1046.81 | Same display |
| 15 | scad | `<1e-300` | -998.42 | -997.49 | Same display |
| 15 | sparse | `<1e-300` | -1170.33 | -1169.97 | Same display |
| 15 | tab_perm | `2.3e-183` | — | — | Incomplete test |
| 20 | dart | `1.0e-282` | -287.38 | -286.83 | Different display |
| 20 | lasso | `<1e-300` | -317.32 | -316.90 | Same display |
| 20 | linear | `6.0e-123` | -134.89 | -134.11 | Different display |
| 20 | tab_shap | `3.5e-106` | — | — | Incomplete test |

## How I computed the bounds

For a family of size *m*, I sort the *k* known unadjusted p-values in ascending order. For rank *i*, starting at 1, the multiplier lies between *k − i + 1* and *m − i + 1*. I take the cumulative maximum of each sequence of products, capped at 1. An unknown p-value preceding a known one cannot exceed the product of that next known value and its largest possible multiplier. Setting all unknown p-values to 0 or all to 1 gives the two extremes.

The [numerical results](bounds.csv) retain the logarithms before rounding, even for p-values so small that double precision represents them as zero. Run `python -m scripts.standard_bounds` to repeat this check without training.
