# SelectPFN · Standard model evaluation on 7,200 datasets

The [model with seed 0](../colab-main-0-paper-80000.json) completed 80,000 updates. This independent simulation covers 50 repetitions of each of the 144 configurations. The 12 comparison methods from Table 15 included here use the same 7,200 test datasets. The TabPFN permutation study and the large model comparisons follow separate protocols.

### Table 1 · The final model at 80,000 steps

Each estimate for the 7,200 test datasets is followed by its 95% interval. I compute the difference by subtracting the published figure from my estimate. A lower false discovery proportion is better. Higher values are better for the other four metrics.

| Metric | Colab model | Paper · 80,000 steps | Difference |
|---|---:|---:|---:|
| Area under the precision–recall curve | 0.7975 [0.7921, 0.8028] | 0.754 [0.748, 0.759] | 0.0435 |
| Area under the ROC curve | 0.9400 [0.9380, 0.9421] | 0.922 [0.919, 0.924] | 0.0180 |
| Recall of active variables | 0.6704 [0.6635, 0.6775] | 0.612 [0.605, 0.619] | 0.0584 |
| False discovery proportion | 0.0725 [0.0688, 0.0762] | 0.070 [0.066, 0.073] | 0.0025 |
| Exact recovery | 0.2447 [0.2350, 0.2553] | 0.192 [0.183, 0.202] | 0.0527 |

The [intervals by checkpoint](main_intervals.csv) come from 2,000 resamples of whole datasets with the model weights held fixed. They describe variation across test datasets. Measuring variation across training runs requires multiple seeds.

### What changed over the final 31,933 updates?

I evaluated both checkpoints from the same run on the same 7,200 datasets. These 7,200 datasets include the first 720 cases. I subtract the value at 48,067 steps from the final value. A lower false discovery proportion is better. Higher values are better for the other four metrics.

| Metric | 48,067 steps | 80,000 steps | Paired difference and 95% interval |
|---|---:|---:|---:|
| AUPRC | 0.7845 | 0.7975 | 0.0130 [0.0120, 0.0140] |
| AUROC | 0.9364 | 0.9400 | 0.0036 [0.0031, 0.0040] |
| Recall | 0.6516 | 0.6704 | 0.0187 [0.0168, 0.0207] |
| False discovery proportion | 0.0828 | 0.0725 | -0.0103 [-0.0130, -0.0075] |
| Exact recovery | 0.2117 | 0.2447 | 0.0331 [0.0268, 0.0390] |

The [paired intervals](full_main_contrasts.csv) use the same datasets in both columns for each resample. They describe the differences between these two sets of weights on the reconstructed simulations. Variation across training seeds remains unmeasured at this scale.

### How much of the AUPRC difference comes from design D?

Each of the four designs contributes a quarter of the mean. The A, B and C column pools the 5,400 cases from the first three designs. D covers 1,800 cases. Its contribution is a quarter of the difference from the value for D in Figure 1 of the paper. I add the contributions with their signs.

| Steps | A, B and C | D | Overall | Overall difference | Contribution of D |
|---:|---:|---:|---:|---:|---:|
| Figure 1 ≈ | 0.7790 | 0.6774 | 0.7536 | — | — |
| 7,698 | 0.7055 | 0.7431 | 0.7149 | -0.0387 | 0.0164 |
| 21,543 | 0.7278 | 0.7741 | 0.7394 | -0.0142 | 0.0242 |
| 36,662 | 0.7766 | 0.7924 | 0.7805 | 0.0270 | 0.0287 |
| 48,067 | 0.7799 | 0.7982 | 0.7845 | 0.0309 | 0.0302 |
| 80,000 | 0.7933 | 0.8100 | 0.7975 | 0.0439 | 0.0331 |

The figure gives approximate values. Allowing for rounding in the tables, the contribution of D at 80,000 steps lies between 0.0312 and 0.0337. These [rounding bounds](main_designs.csv) describe the precision of the published numbers. They do not measure statistical variation.

The fixed weights of the network that generates responses for D are unknown. This breakdown locates the differences but cannot establish their cause. The main result includes all four designs.

### On how many datasets does the standard model rank active variables better?

Each row compares the standard model with seed 0 against another method on the same datasets. A win requires a strictly higher AUPRC. I count ties separately. The mean difference also captures the size of each gain or loss. The 95% intervals come from 2,000 resamples of whole pairs.

**Table 15 · 7,200 datasets per method**

| Method | Wins | Ties | Losses | Mean difference and interval | Published difference |
|---|---:|---:|---:|---:|---:|
| DART | 6,090 | 884 | 226 | 0.2627 [0.2573, 0.2681] | 0.254 |
| BART | 6,045 | 888 | 267 | 0.2301 [0.2252, 0.2347] | 0.216 |
| Lasso | 6,227 | 423 | 550 | 0.2575 [0.2524, 0.2627] | 0.242 |
| Elastic Net | 6,240 | 413 | 547 | 0.2550 [0.2496, 0.2602] | 0.263 |
| SCAD | 6,199 | 431 | 570 | 0.2627 [0.2575, 0.2680] | 0.240 |
| MCP | 6,391 | 421 | 388 | 0.2860 [0.2807, 0.2917] | 0.244 |
| DC-SIS | 6,770 | 108 | 322 | 0.2642 [0.2600, 0.2684] | 0.254 |
| HSIC-Lasso | 6,824 | 159 | 217 | 0.2537 [0.2501, 0.2575] | 0.233 |
| GP-ARD | 6,357 | 423 | 420 | 0.2343 [0.2297, 0.2387] | 0.250 |
| Group-MCP | 6,846 | 100 | 254 | 0.3542 [0.3486, 0.3596] | 0.267 |
| LassoNet | 6,823 | 173 | 204 | 0.2867 [0.2823, 0.2910] | 0.211 |
| Sparse Bayesian network | 7,141 | 12 | 47 | 0.4923 [0.4873, 0.4972] | 0.395 |

The [differences by method](standard_pairs.csv) include the two-sided Wilcoxon p-value and its base-ten logarithm, which remains readable when the p-value is too small to represent directly. Holm corrections require the full family. Comparisons with TabPFN have their own sample sizes, and the large network requires a separate training run. Implementation choices may affect the differences, particularly for Group-MCP and the sparse Bayesian network.

The [unrounded results](comparison.csv) cover the complete standard model results for Tables 1 and 16 and the twelve available comparisons from Table 15. The [full grid by design and step](full_main_grid.csv) distinguishes the first 720 cases from the additional 6,480. The [protocol](../../../METHODOLOGY.md) describes my reconstruction choices and how I calculated the intervals.
