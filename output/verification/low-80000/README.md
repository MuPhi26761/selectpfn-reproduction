# SelectPFN · Results for the standard model with seed 0

This summary covers one row from Table 3 and three comparisons from Table 20. I compare results from my independent simulations with the published values. I verified all 50 repetitions for each of the 48 configurations.

### Table 3 · Selection among 20 predictors

I evaluated the standard model with seed 0 at 80,000 steps on all 2,400 reconstructed datasets. The 95% intervals capture variation across test datasets with the weights held fixed. The last column subtracts the published value from my estimate.

| Metric | Colab model | Paper | Difference |
|---|---:|---:|---:|
| AUPRC | 0.9329 [0.9287, 0.9371] | 0.916 [0.911, 0.920] | 0.0169 |
| Recall | 0.8145 [0.8061, 0.8233] | 0.756 [0.747, 0.766] | 0.0585 |
| False discovery proportion | 0.0770 [0.0715, 0.0827] | 0.070 [0.065, 0.075] | 0.0070 |

| Design | Datasets | My AUPRC | Paper | Difference |
|---|---:|---:|---:|---:|
| A | 600 | 0.9469 | 0.956 | -0.0091 |
| B | 600 | 0.9400 | 0.934 | 0.0060 |
| C | 600 | 0.9047 | 0.892 | 0.0127 |
| D | 600 | 0.9399 | 0.881 | 0.0589 |

Each design accounts for a quarter of the result. Design D therefore contributes 0.0147 to the overall AUPRC difference, subject to rounding of the published values. This breakdown locates the difference but cannot establish its cause.

The [unrounded results](comparison.csv) use the weights of the [final model](../colab-main-0-paper-80000.json). The simulations reflect my [reconstruction choices](../../../EXPERIENCES.md). The paper does not give the exact algorithm for generating per-dataset seeds or the network weights for design D.

### On how many datasets does the standard model rank active variables better?

Each row compares the standard model with seed 0 against another method on the same datasets. A win requires a strictly higher AUPRC. I count ties separately. The mean difference also captures the size of each gain or loss. The 95% intervals come from 2,000 resamples of whole pairs.

**Table 20 · 2,400 datasets per method**

| Method | Wins | Ties | Losses | Mean difference and interval | Published difference |
|---|---:|---:|---:|---:|---:|
| LinearPFN | 1,401 | 570 | 429 | 0.0503 [0.0466, 0.0540] | 0.050 |
| DART | 1,771 | 534 | 95 | 0.1774 [0.1704, 0.1847] | 0.173 |
| Lasso | 1,947 | 268 | 185 | 0.2180 [0.2097, 0.2258] | 0.197 |

The [differences by method](standard_pairs.csv) include the two-sided Wilcoxon p-value and its base-ten logarithm, which remains readable when the p-value is too small to represent directly. Holm corrections require the full family. Comparisons with TabPFN have their own sample sizes, and the large network requires a separate training run. Implementation choices may affect the differences, particularly for Group-MCP and the sparse Bayesian network.

**The difference from LinearPFN rounds to +0.050**, as in the paper. My 95% interval rounds to [0.047, 0.054], compared with [0.046, 0.054] in the paper. Both methods have higher AUPRC in my simulations than in the paper. The difference between them is similar. The [detailed results for Table 20](table20.csv) distinguish the mean, the interval bounds and the Wilcoxon test.

For each comparison, I checked the identifiers and fingerprints of all 2,400 datasets. One pair of Lasso signatures differs because of rounding at the tenth decimal place. I reconstructed both fingerprints and verified how close the value was to the rounding boundary. The [protocol](../../../METHODOLOGY.md) describes the checks across machines.
