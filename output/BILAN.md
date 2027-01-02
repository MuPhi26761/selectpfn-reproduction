# SelectPFN · Reproduction report

This version corresponds to measurement archive `ca1a8ae7cd7fdd63…`. The figures below cover saved and verified results. An ongoing run may have progressed further.

**I reproduced the rendering of all 59 pages. The experimental results still differ.** The [PDF check](../reference/render_audit.json) compares text and pixels at 144 dpi. Independently recomputing the tables and figures from the saved data reproduced this version’s numerical files byte for byte.

[Compare results](compare/index.html) · [Tables and figures in PDF](pdf/SelectPFN-comparison.pdf) · [Dashboard](budget/index.html) · [Research report](pdf/SelectPFN-independent.pdf)

## Results for the model trained on Colab

The standard model with seed 0 completed **80,000 updates**. This archive contains **50,990 of 50,990 evaluations** and **9 of 9 complete series**. Several tables reuse the same datasets. I describe the smaller runs on the Mac separately below.

| Table | Metric | Cases included / planned | Final model | Paper | Coverage |
|---:|---|---:|---:|---:|---|
| 1 | Ranking of active variables · AUPRC | 7,200 / 7,200 | 0.7975 | 0.754 | Complete |
| 1 | Exact recovery | 7,200 / 7,200 | 0.2447 | 0.192 | Complete |
| 1 | False discovery proportion | 7,200 / 7,200 | 0.0725 | 0.070 | Complete |
| 3 | Ranking among 20 variables · AUPRC | 2,400 / 2,400 | 0.9329 | 0.916 | Complete |
| 6 | 50% detection threshold for the second interaction | 3,000 / 3,000 | 197.6 | 249 | Complete |
| 8 | Mean calibration error | 10,000 / 10,000 | 0.00067 | 0.0005 | Complete |
| 11 | Exact recovery on design C at 800 rows | 540 / 540 | 0.3093 | 0.244 | Complete |
| 12 | OpenML with simulated responses · AUPRC | 1,400 / 1,400 | 0.5658 | 0.517 | Complete |
| 13 | OpenML with observed responses · RMSE / TabPFN | 350 / 350 | 1.2270 | 1.325 | Complete |
| 19 | RMSE / noise on design C at 800 rows | 540 / 540 | 1.1721 | 1.219 | Complete |
| 9 | Simulations · RMSE / TabPFN | 2,160 / 7,200 | 0.9509 | 0.946 | Partial |

A higher AUPRC indicates a better ranking. An RMSE / TabPFN ratio below 1 favors SelectPFN. The “Cases included / planned” and “Coverage” columns refer to each metric, including the number of comparisons possible with TabPFN.

Of the **205 metrics** for the standard model computed at the required sample sizes, **34** agree at the published precision, including interval bounds. Of those matches, **13** are p-values. The [count by metric](verification/standard_scope.csv) includes results repeated across tables. Agreement after rounding does not establish that the datasets are identical.

## Main and reduced training runs

At each step, the network processes a batch of simulated tables. It learns to identify active variables and predict the response for new rows, then updates its weights once. The number of cells in a table is the number of rows times the number of predictors. The number of tables in a batch depends on their size.

The two runs below use the same architecture and random seed. Each has its own weights and step counter. I count their steps separately.

| Training run for `main-0` | Verified steps | Planned steps | Target cells per batch | Tables seen |
|---|---:|---:|---:|---:|
| Main | 80,000 | 80,000 | 350,000 | 10,320,375 |
| Reduced | 4,000 | 4,000 | 16,000 | 24,332 |

Over the full [training schedule](budget/training.csv), the reduced standard model processes about 0.39% as many cells as the main model. Runtime also depends on the dimensions of each table.

I count a training run as complete once I have verified the weights at its final planned step. An evaluation is complete once I have measured every case. A model can have several evaluations. I assess agreement with the paper separately.


## Which table entries depend on the standard model with seed 0?

The 9 test series for this model cover 50,990 evaluations, counting selection and prediction on shared datasets separately. The [breakdown by metric](verification/standard_scope.csv) lists **230 metrics across 16 tables** that focus on the standard model. The paper’s 848 metrics include results repeated across tables. I group each estimate with its interval or standard error where available. I exclude sample counts and the parameters in Table 14.

| Additional data needed beyond the final weights and their evaluations | Metrics |
|---|---:|
| No comparison method needed | 174 |
| Comparison with all reference cases available | 31 |
| Comparison with missing reference cases | 8 |
| Holm correction across the full family, including the large network | 17 |

All nine evaluation series for this model are complete. Of the **205 metrics** computed at the reference sample sizes, **34** agree at the published precision, including uncertainty. **25 metrics** remain incomplete. 8 metrics still depend on comparisons with a reference method across all cases. 17 Holm-adjusted values require every test in their family, including those for the large network. The incomplete comparisons involve `tab_all`, `tab_perm`, `tab_shap`. I exclude reduced runs and intermediate measurements from this count.

### Do the differences between methods agree?

Of the **15 complete paired AUPRC comparisons** for the standard model in Tables 15 and 20, **15** favor SelectPFN on average in both studies. Allowing for the precision of the published figures, the intervals overlap in 4 cases and are disjoint in 11. These comparisons precede the Holm correction across the full family.

In total, **33 complete metrics for the standard model** have a point estimate and two numerical bounds. I count each published row, including results repeated across tables. I regenerated the simulations independently.

| Interval comparison | Count |
|---|---:|
| Overlap regardless of rounding | 10 |
| Disjoint regardless of rounding | 22 |
| Conclusion depends on rounding | 1 |

At the paper’s precision, 2 of these 33 point estimates agree. In **0** cases, both bounds also agree. The [interval details](verification/interval_diagnostics.csv) cover all methods. Overlap is descriptive and cannot establish equivalence between the studies.

## Progress on the reduced protocol

| Work | Completed | Planned |
|---|---:|---:|
| Training runs | 17 | 17 |
| Parameter updates | 52,000 | 52,000 |
| Model evaluations | 44 | 44 |
| Cases evaluated for these models | 28,936 | 28,936 |
| Comparisons with other methods | 42 | 42 |
| Cases evaluated for comparisons | 18,906 | 18,906 |

**42 of 44 evaluations** also reached the [paper’s test counts](extended/coverage.csv) using the same reduced model weights. They cover 209,840 observations, including 28,468 already counted in the initial tests. One case evaluated on two models counts as two observations. Extending the tests requires no additional training.

Each reduced run retains the network dimensions, simulation families and maximum table sizes. It uses 5% of the updates with a batch target of 16,000 cells compared with 350,000 in the main run. The cost of an update depends on the table dimensions and the model.

### What do the 17 reduced training runs cover?

Each row groups models with the same schedule. The last two columns give planned steps per model. The original batch target is 350,000 cells, halfway through the paper’s range of 300,000 to 400,000. I assumed the mixture variant follows the standard schedule. For knockoff+, I used the upper end of the range of 50,000 to 60,000 steps.

| Family | Reduced runs completed | Reduced steps | Reference steps |
|---|---:|---:|---:|
| Standard model, seeds 0, 1 and 2 | 3 / 3 | 4,000 | 80,000 |
| Large network | 1 / 1 | 6,000 | 120,000 |
| Modified simulation mixture | 1 / 1 | 4,000 | 80,000 |
| Interaction frequency, Table 6 | 9 / 9 | 2,000 | 40,000 |
| Knockoff+ controls | 1 / 1 | 3,000 | 60,000 |
| Gaussian processes, standard network | 1 / 1 | 5,000 | 100,000 |
| Gaussian processes, large network | 1 / 1 | 4,000 | 80,000 |

The two standard Gaussian process evaluations use weights saved at two points in the same run. I track the main model with batches of 350,000 cells and the additional 100,000-step small-batch Gaussian process run separately.

## Main results

AUPRC measures how well the model ranks relevant variables. Higher values are better. Within each column, all methods use the same cases. The first 720 cases are part of the 7,200.

| Model | Steps | AUPRC on 720 cases | AUPRC on 7,200 cases |
|---|---:|---:|---:|
| Reduced · main-0 | 4,000 | 0.6104 | 0.6123 |
| Reduced · main-1 | 4,000 | 0.6200 | 0.6213 |
| Reduced · main-2 | 4,000 | 0.6208 | 0.6239 |
| Reduced · ablation | 4,000 | 0.6117 | 0.6116 |
| Reduced · large | 6,000 | 0.6445 | 0.6452 |
| Original batches | 7,698 | 0.7120 | 0.7149 |
| Original batches | 21,543 | 0.7333 | 0.7394 |
| Original batches | 36,662 | 0.7754 | 0.7805 |
| Original batches | 48,067 | 0.7809 | 0.7845 |
| Original batches | 80,000 | 0.7943 | 0.7975 |

Across the three training seeds, the mean for the reduced models changes from **0.6171** to **0.6192** when I extend the test. Table 11 reports a mean of **0.750**. Increasing the number of cases has little effect on the mean.

I verified the main Colab run with the original batches through **80,000 of 80,000 steps**. Table 1 reports 0.754 for the final model. The final model scores 0.797462 on the 7,200 cases.

### Table 1 · The final model at 80,000 steps

Each estimate for the 7,200 test datasets is followed by its 95% interval. I compute the difference by subtracting the published figure from my estimate. A lower false discovery proportion is better. Higher values are better for the other four metrics.

| Metric | Colab model | Paper · 80,000 steps | Difference |
|---|---:|---:|---:|
| Area under the precision–recall curve | 0.7975 [0.7921, 0.8028] | 0.754 [0.748, 0.759] | 0.0435 |
| Area under the ROC curve | 0.9400 [0.9380, 0.9421] | 0.922 [0.919, 0.924] | 0.0180 |
| Recall of active variables | 0.6704 [0.6635, 0.6775] | 0.612 [0.605, 0.619] | 0.0584 |
| False discovery proportion | 0.0725 [0.0688, 0.0762] | 0.070 [0.066, 0.073] | 0.0025 |
| Exact recovery | 0.2447 [0.2350, 0.2553] | 0.192 [0.183, 0.202] | 0.0527 |

The [intervals by checkpoint](verification/panels/main_intervals.csv) come from 2,000 resamples of whole datasets with the model weights held fixed. They describe variation across test datasets. Measuring variation across training runs requires multiple seeds.

### What changed over the final 31,933 updates?

I evaluated both checkpoints from the same run on the same 7,200 datasets. These 7,200 datasets include the first 720 cases. I subtract the value at 48,067 steps from the final value. A lower false discovery proportion is better. Higher values are better for the other four metrics.

| Metric | 48,067 steps | 80,000 steps | Paired difference and 95% interval |
|---|---:|---:|---:|
| AUPRC | 0.7845 | 0.7975 | 0.0130 [0.0120, 0.0140] |
| AUROC | 0.9364 | 0.9400 | 0.0036 [0.0031, 0.0040] |
| Recall | 0.6516 | 0.6704 | 0.0187 [0.0168, 0.0207] |
| False discovery proportion | 0.0828 | 0.0725 | -0.0103 [-0.0130, -0.0075] |
| Exact recovery | 0.2117 | 0.2447 | 0.0331 [0.0268, 0.0390] |

The [paired intervals](verification/panels/full_main_contrasts.csv) use the same datasets in both columns for each resample. They describe the differences between these two sets of weights on the reconstructed simulations. Variation across training seeds remains unmeasured at this scale.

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

The figure gives approximate values. Allowing for rounding in the tables, the contribution of D at 80,000 steps lies between 0.0312 and 0.0337. These [rounding bounds](verification/panels/main_designs.csv) describe the precision of the published numbers. They do not measure statistical variation.

The fixed weights of the network that generates responses for D are unknown. This breakdown locates the differences but cannot establish their cause. The main result includes all four designs.

### How sensitive is design D to the choice of weights?

This check uses two repetitions of each configuration of D. Each response generator uses the same weights across all datasets. At each checkpoint, I hold the predictors, active indices, standardized noise, signal-to-noise ratio and SelectPFN model fixed. Only the generator network changes.

| Steps | Study | Datasets | Original AUPRC | Mean of 64 other draws | Draws above the original |
|---:|---|---:|---:|---:|---:|
| 36,662 | Main | 72 | 0.7946 | 0.6886 | 2 / 64 |
| 36,662 | 20 variables | 24 | 0.9104 | 0.8829 | 12 / 64 |
| 36,662 | Real predictors | 28 | 0.4997 | 0.4670 | 8 / 64 |
| 80,000 | Main | 72 | 0.8071 | 0.7017 | 2 / 64 |
| 80,000 | 20 variables | 24 | 0.9240 | 0.8873 | 9 / 64 |
| 80,000 | Real predictors | 28 | 0.5215 | 0.4821 | 7 / 64 |

The [results by draw](verification/panels/design_D_by_weight.csv) and their [spread](verification/panels/design_D_sensitivity.csv) measure sensitivity to this choice. I keep the original draw with seed 0 for all main comparisons. None of these draws identifies the author’s weights.

### Does the model’s improvement depend on the generator for D?

The four designs A, B, C and D carry equal weight in each of the first two repetitions of every configuration. I keep the responses for A, B and C and replace the generator for D. I use the same draw at both checkpoints. The last column counts alternative draws for which overall AUPRC increases between checkpoints.

| Study | Datasets per draw | 80,000 steps, original draw | 80,000 steps, mean of 64 other draws | Mean gain since 36,662, other draws | Draws with a gain |
|---|---:|---:|---:|---:|---:|
| Main | 288 | 0.8028 | 0.7765 | 0.0195 | 64 / 64 |
| 20 variables | 96 | 0.9234 | 0.9142 | 0.0045 | 64 / 64 |
| Real predictors | 112 | 0.5722 | 0.5624 | 0.0182 | 64 / 64 |

These [comparisons by draw](verification/panels/design_D_paired.csv) share the same data. Their mean measures sensitivity to the generator on this subset. The Table 1 result retains its 7,200 datasets and original generator.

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

**Table 20 · 2,400 datasets per method**

| Method | Wins | Ties | Losses | Mean difference and interval | Published difference |
|---|---:|---:|---:|---:|---:|
| LinearPFN | 1,401 | 570 | 429 | 0.0503 [0.0466, 0.0540] | 0.050 |
| DART | 1,771 | 534 | 95 | 0.1774 [0.1704, 0.1847] | 0.173 |
| Lasso | 1,947 | 268 | 185 | 0.2180 [0.2097, 0.2258] | 0.197 |

The [differences by method](verification/panels/standard_pairs.csv) include the two-sided Wilcoxon p-value and its base-ten logarithm, which remains readable when the p-value is too small to represent directly. Holm corrections require the full family. Comparisons with TabPFN have their own sample sizes, and the large network requires a separate training run. Implementation choices may affect the differences, particularly for Group-MCP and the sparse Bayesian network.

### Tables 15 and 20 · How does SelectPFN compare with TabPFN on the first repetition?

Here TabPFN ranks the variables. I compare selection AUPRC on the same datasets at 4,000 and 80,000 steps. A positive difference favors SelectPFN. Each row covers one repetition of every configuration. The two rows for each method use the same datasets.

| Method | Steps | Datasets / planned | SelectPFN AUPRC | TabPFN AUPRC | Difference and 95% CI | Paper difference | Wins / ties / losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Permutation | 4,000 | 144 / 1,440 | 0.6248 | 0.6411 | -0.0163 [-0.0413, 0.0090] | 0.147 | 61 / 10 / 73 |
| Permutation | 80,000 | 144 / 1,440 | 0.8107 | 0.6411 | 0.1696 [0.1409, 0.1978] | 0.147 | 111 / 28 / 5 |
| SHAP | 4,000 | 48 / 960 | 0.8284 | 0.8879 | -0.0595 [-0.0788, -0.0398] | 0.090 | 6 / 6 / 36 |
| SHAP | 80,000 | 48 / 960 | 0.9266 | 0.8879 | 0.0387 [0.0196, 0.0590] | 0.090 | 28 / 16 / 4 |

The permutation test uses **one of eight TabPFN estimators** on 144 of 1,440 datasets. SHAP uses all eight on 48 of 960 datasets. The intervals come from 2,000 resamples of paired scores. The [results by design](verification/panels/importance_pairs.csv) remain exploratory. The full-sample tests and Holm corrections for both tables remain incomplete.

#### Table 15 · Effect of the number of TabPFN estimators

Each row covers the first repetition of the 48 configurations at a fixed number of predictors. Both versions of TabPFN use the same datasets and permutation seeds. I report paired AUPRC differences with 95% intervals. The paper pools three predictor counts over ten repetitions, for a total of 1,440 datasets.

| Predictors | Datasets | Standard at 80,000 steps | TabPFN with 1 | TabPFN with 8 | Standard minus TabPFN with 8 | TabPFN with 8 minus TabPFN with 1 |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 48 | 0.8935 | 0.7457 | 0.7781 | 0.1154 [0.0760, 0.1595] | 0.0324 [0.0066, 0.0611] |

This [eight-estimator check](verification/panels/permutation_ensemble.csv) covers only part of the sample. I exclude it from the Holm correction in Table 15.

The [GPU report](verification/a100/README.md) distinguishes the speed trials from the main training run. The [Colab notebook](colab/gpu/SelectPFN_GPU.ipynb) resumes with the original batches at step 48,067 on a G4, L4 or T4. Run `python -m scripts.build_gpu` to rebuild its kit from the [verified starting point](colab/a100/SelectPFN-A100-48067.zip).

[Comparison on NVIDIA L4](verification/a100/index.html). Throughput increased by **13.6%** across the two validation windows combined. These measurements include data generation. I used independent copies for the trials.

I switched a copy of the model at step 48,067 to batches of 16,000 cells. This [separate experiment](verification/continuation-transfer.json) reached 48,811 steps. It retains the optimizer state and learning rate schedule.

[Ten independent groups of cases](verification/panels/full_main_blocks.csv) let me check how much a test with five repetitions per configuration varies with the weights held fixed.

### How does changing the training mixture affect the results?

Both reduced models received 4,000 updates. The Table 5 variant removes the pure interaction family, redistributes the weights and disables both the weak-effect regime and the omission of some main effects. For each dataset, I subtract the variant’s AUPRC from the reduced standard model’s AUPRC. A positive difference favors the reduced standard model.

| Design | Paired cases | Standard | Variant | Difference | 95% interval |
|---|---:|---:|---:|---:|---:|
| Overall | 7,200 | 0.6123 | 0.6116 | 0.0007 | [-0.0009, 0.0023] |
| A | 1,800 | 0.7375 | 0.7576 | -0.0201 | [-0.0228, -0.0173] |
| B | 1,800 | 0.7287 | 0.7548 | -0.0260 | [-0.0290, -0.0232] |
| C | 1,800 | 0.3552 | 0.3072 | 0.0480 | [0.0446, 0.0517] |
| D | 1,800 | 0.6277 | 0.6267 | 0.0011 | [-0.0014, 0.0035] |

The paper reports a difference of 0.026 overall and 0.106 on C. The [paired intervals](verification/panels/ablation_by_design.csv) use 2,000 resamples of the cases with the weights held fixed. They do not measure variation across training runs.

### How much does the large reduced model gain on the same datasets?

The reduced standard model uses 4,000 steps and the large network uses 6,000. The AUPRC difference compares runs that differ in both architecture and duration. Each test dataset counts once in the paired 95% interval.

| Shared datasets | Standard | Large network | Large minus standard |
|---:|---:|---:|---:|
| [720](budget/report/comparison.csv) | 0.6104 | 0.6445 | 0.0341 [0.0294, 0.0389] |
| [7,200](extended/comparison.csv) | 0.6123 | 0.6452 | 0.0329 [0.0314, 0.0344] |
| Paper · 7,200 | 0.754 | 0.771 | 0.017 [0.016, 0.018] |

Tables 2 and 15 report the same contrast. The paper uses 80,000 and 120,000 steps.

### How much do the three standard training runs vary?

[Table 11](extended/comparison.csv) compares seeds 0, 1 and 2. Each row below has the paper’s test counts for all three reduced networks. I report the mean and standard deviation of the three estimates. The published value of 0.000 reflects rounding.

| Metric | Datasets per seed | Reduced · 4,000 steps | Paper · 80,000 steps |
|---|---:|---:|---:|
| Overall AUPRC | 7,200 | 0.6192 ± 0.0061 | 0.750 ± 0.003 |
| Exact recovery | 7,200 | 0.0112 ± 0.0030 | 0.185 ± 0.007 |
| AUPRC on design C | 1,800 | 0.3680 ± 0.0114 | 0.597 ± 0.010 |
| Calibration error | 10,000 | 0.00360 ± 0.00216 | 0.001 ± 0.000 |
| Exact recovery on C at 800 rows | 540 | 0.0000 ± 0.0000 | 0.202 ± 0.037 |

Seed 0 alone at 80,000 steps lets me evaluate the reference network. Measuring the variability reported in the paper also requires seeds 1 and 2 at the same scale.

### Does the model recover all six active variables on design C at 800 rows?

Recovery is exact when all six active variables have probabilities above 0.5 and no other variable exceeds that threshold. I used the [same 90 datasets](verification/panels/checkpoint_estimates.csv) at every checkpoint, with five repetitions for each of the 18 configurations. The last two columns give the mean fraction of active variables missed and the mean fraction of inactive variables selected.

| Run | Steps | Exact recoveries | Exact recovery rate | Miss rate | False positive rate |
|---|---:|---:|---:|---:|---:|
| Reduced | 4,000 | 0 / 90 | 0.0000 | 0.7074 | 0.00559 |
| Main | 7,698 | 2 / 90 | 0.0222 | 0.3222 | 0.02368 |
| Main | 21,543 | 5 / 90 | 0.0556 | 0.3296 | 0.00228 |
| Main | 36,662 | 13 / 90 | 0.1444 | 0.2574 | 0.00186 |
| Main | 48,067 | 24 / 90 | 0.2667 | 0.2259 | 0.00105 |
| Main | 80,000 | 27 / 90 | 0.3000 | 0.1852 | 0.00109 |

For seed 0, Table 11 reports 0.244 on 540 datasets after 80,000 steps. The [paired differences](verification/panels/checkpoint_pairs.csv) cover the 90 datasets shared across my evaluations. Multiple checkpoints from the same run represent a single seed.

### How do the models differ on the same 9,720 datasets?

At 80,000 updates, the standard model recovers the exact set of active variables in **4,177 of 9,720 cases**, compared with 658 for the reduced model with seed 0 at 4,000 updates. Only the former succeeds in 3,553 cases and only the latter in 34. The difference is 36.20 percentage points [95% interval from 35.22 to 37.18]. Training duration and batch size change together.

On the 540 datasets for C with 800 rows, the standard model finds the interaction pair in 191 cases. It recovers all six active variables with no errors in **167 cases**, a rate of 0.3093. The paper reports 0.244 for seed 0 in Table 11. The [18 groups in Tables 4 and 18](verification/panels/standard_support.csv) detail missed variables, false selections and the effect of probabilities equal to 0.5.

#### Design D · Effect of the response generator

The paper does not provide the network weights used to simulate responses for design D. I held the model at 80,000 steps, the predictors, the active variables and the standardized noise fixed. Only the response generator changed. Each draw applies to the same 36 datasets per sample size from the first two repetitions.

| Rows | Exact recoveries with the original draw | Original rate | Mean of the 64 other rates | Range of other rates |
|---:|---:|---:|---:|---:|
| 100 | 1 / 36 | 0.0278 | 0.0026 | 0.0000 to 0.0556 |
| 300 | 11 / 36 | 0.3056 | 0.0551 | 0.0000 to 0.2778 |
| 800 | 24 / 36 | 0.6667 | 0.2639 | 0.0000 to 0.6944 |

The [65 draws](verification/panels/design_D_recovery.csv) reuse the same datasets. The spread measures sensitivity to this choice. The main result on 540 datasets per sample size retains the original draw. I evaluated the 36 datasets with 800 rows separately using the same 65 generators.

### How does interaction frequency affect selection?

I trained the nine models in Table 6 for 2,000 of the 40,000 steps specified in the paper. The weight ω is the fraction of simulations devoted to pure interactions. The other six families retain their relative proportions.

AUPRC measures ranking quality on 3,000 cases per model. Detection is the mean fraction of the two interacting variables selected at a threshold of 0.5 across the 100 cases with 1,000 rows and a signal-to-noise ratio of 20. It equals 0.5 when the model selects exactly one of the two variables in each case.

| Weight ω | Seed | AUPRC | Paper | Detection | Paper |
|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 0.5987 | 0.795 | 0.0000 | 0.09 |
| 1% | 0 | 0.5814 | 0.810 | 0.0000 | 0.30 |
| 1% | 1 | 0.5671 | 0.814 | 0.0000 | 0.30 |
| 3% | 0 | 0.6288 | 0.823 | 0.0000 | 0.32 |
| 3% | 1 | 0.5653 | 0.825 | 0.0000 | 0.48 |
| 12% | 0 | 0.6206 | 0.870 | 0.0000 | 0.99 |
| 12% | 1 | 0.6058 | 0.873 | 0.0000 | 0.99 |
| 30% | 0 | 0.6597 | 0.901 | 0.0000 | 1.00 |
| 30% | 1 | 0.6797 | 0.888 | 0.0000 | 1.00 |

Each model uses the same 200 datasets across two settings from Table 6, one with 800 rows and a signal-to-noise ratio of 5, the other with 1,000 rows and a ratio of 20. Neither interaction variable exceeds the threshold for any model tested. The largest observed probability for these two variables is 0.2465. The [counts by configuration](extended/omega_conditions.csv) show how many datasets lead to zero, one or two selected variables after column permutation.

The [paired contrasts](extended/omega_contrasts.csv) compare weights at a fixed seed and seeds at a fixed weight. Their detection measure pools all 30 configurations. The [full table](extended/comparison.csv) lists the paper’s other metrics.

### Table 6 · What changes after 40,000 steps with small batches?

I have complete comparisons for **2 of 9 variants**. Each row uses the same 3,000 test datasets at 2,000 and 40,000 steps. I trained the two networks separately with the same target of 16,000 cells. The detection columns refer to x₃ and x₄ at the indicated sample sizes and signal-to-noise ratios.

| Weight | Seed | Training at 40,000 | AUPRC at 2,000 | AUPRC at 40,000 | Paper | Change and 95% CI | Detection at 40,000 / paper (800, 5) | Detection at 40,000 / paper (1,000, 20) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0% | 0 | Apple M5 Pro (bf16) | 0.5987 | 0.7216 | 0.795 | 0.1229 [0.1194, 0.1263] | 0.005 / 0.01 | 0.000 / 0.09 |
| 30% | 0 | Apple M5 Pro (bf16) | 0.6597 | 0.8072 | 0.901 | 0.1475 [0.1433, 0.1519] | 0.100 / 0.89 | 0.210 / 1.00 |

Each model uses the same 200 datasets across two settings from Table 6, one with 800 rows and a signal-to-noise ratio of 5, the other with 1,000 rows and a ratio of 20. The [counts by configuration](omega-compact/omega_conditions.csv) show how many datasets lead to zero, one or two selected variables after column permutation.

The [paired intervals](verification/panels/omega_training_pairs.csv) use 2,000 resamples of the test datasets. They measure uncertainty for these specific weights. The learning rate schedules differ between runs. The hardware and precision columns in the paired file identify GPU changes. When the hardware changes, I cannot attribute the entire difference to training duration. The [comparison with the paper](compare/index.html#prior) and the [full report](omega-compact/index.html) give the detection thresholds.

#### Observed effects on the same datasets at 40,000 steps

Each row subtracts the first measurement from the second. For seed 0, I start at a weight of 0%. When the seed changes, the weight stays fixed. The last column counts datasets where the second measurement is higher, equal or lower.

| Change | Same hardware and precision | Metric | Difference and 95% CI | Paper difference | Higher / equal / lower |
|---|---|---|---:|---:|---:|
| 0 → 30% | Yes | AUPRC | 0.0855 [0.0825, 0.0885] | 0.106 | 2,583 / 25 / 392 |
| 0 → 30% | Yes | Detection (800, 5) | 0.0950 [0.0550, 0.1450] | 0.880 | 18 / 81 / 1 |
| 0 → 30% | Yes | Detection (1,000, 20) | 0.2100 [0.1550, 0.2700] | 0.910 | 36 / 64 / 0 |

The [paired differences](omega-compact/omega_contrasts.csv) cover 3,000 datasets for AUPRC and 100 per condition for detection. Each dataset retains both decisions for x₃ and x₄. Individual intervals use 2,000 resamples with the networks held fixed and no correction for multiple comparisons. They do not measure variation across training runs. A change of hardware could also contribute to the difference. The reference differences use the rounded values in Table 6.

#### How much information is needed to detect the interactions?

The threshold is the information level at which the fitted curve reaches 50% detection. A lower threshold means easier detection. I compare both training durations for the product of x₁ and x₂ and for the sinusoidal term involving x₃ and x₄.

| Weight | Seed | Pair | 2,000 steps | 40,000 steps and 95% CI | Paper |
|---:|---:|---|---:|---:|---:|
| 0% | 0 | x₁, x₂ | not reached | 220.8 [205.2, 236.1] | 91 |
| 0% | 0 | x₃, x₄ | not reached | not reached | not reached |
| 30% | 0 | x₁, x₂ | 148.9 | 79.0 [70.7, 88.1] | &lt; 56 |
| 30% | 0 | x₃, x₄ | not reached | not reached | 275 |

“Not reached” means the threshold exceeds the tested range. The “&lt;” sign places it below the grid. The counts at [2,000 steps](extended/omega_sweep_counts.csv) and [40,000 steps](omega-compact/omega_sweep_counts.csv) distinguish zero, one or two variables detected in each pair. The intervals use 2,000 resamples of whole datasets to keep both decisions together.

### Figure 3 · Detection across the full grid for design C

The left panel groups the 30 configurations into 20 points by the product of sample size and signal-to-noise ratio. Each dataset contributes two decisions, one for x₃ and one for x₄. The totals below pool all points on the curve. The columns in Table 6 cover only two configurations.

| Steps | Weight | Seeds | Observed detections | Detections inferred from the plot | Points with matching detection counts |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 0% | 1 / 1 | 20 / 6,000 | 149 / 6,000 | 1 / 20 |
| 2,000 | 1% | 2 / 2 | 28 / 12,000 | 715 / 12,000 | 0 / 20 |
| 2,000 | 3% | 2 / 2 | 25 / 12,000 | 955 / 12,000 | 0 / 20 |
| 2,000 | 12% | 2 / 2 | 29 / 12,000 | 3,978 / 12,000 | 0 / 20 |
| 2,000 | 30% | 2 / 2 | 33 / 12,000 | 5,415 / 12,000 | 0 / 20 |
| 40,000 | 0% | 1 / 1 | 91 / 6,000 | 149 / 6,000 | 2 / 20 |
| 40,000 | 30% | 1 / 2 | 411 / 6,000 | 5,415 / 12,000 | Pending |

I reconstructed the [reference counts](../reference/figure3_counts.csv) from the plotted rates and the number of decisions. I compare detection counts only when all planned seeds are available. Equal counts can come from different datasets. The measurements at [2,000 steps](extended/omega_pooled.csv) and at [40,000 steps](omega-compact/omega_pooled.csv) retain both values of the information index, one from the plot and one from the analytical calculation.

### When does the standard model detect interactions?

Each column uses the same 20 datasets at every checkpoint. For each dataset, I count how many of the two variables in the sinusoidal term have inclusion probabilities above 0.5. The denominator of 40 represents 20 pairs. I keep both decisions together when computing the [intervals for differences](verification/panels/checkpoint_pairs.csv).

| Run | Steps | 800 rows, SNR 5 | 1,000 rows, SNR 20 |
|---|---:|---:|---:|
| Reduced | 4,000 | 0 / 40 | 0 / 40 |
| Main | 7,698 | 8 / 40 | 8 / 40 |
| Main | 21,543 | 10 / 40 | 24 / 40 |
| Main | 36,662 | 22 / 40 | 39 / 40 |
| Main | 48,067 | 37 / 40 | 40 / 40 |
| Main | 80,000 | 38 / 40 | 40 / 40 |

The first row comes from a separate run. The other rows follow successive checkpoints of the same network. The paper uses 100 datasets per configuration.

### Table 6 · Interaction detection by the standard model at 80,000 steps

This row covers 3,000 reconstructed datasets, with 100 repetitions of each of the 30 configurations. The total includes the first 20 repetitions per configuration. Here I examine x₃ and x₄ in the sinusoidal term. The table distinguishes the number of datasets where the model selects both variables from the fraction of individual detections out of 200 possible.

| Rows | SNR | Neither | One only | Both | Detections | Rate | Paper |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 5 | 3 | 3 | 94 | 191 / 200 | 0.955 | 0.97 |
| 1,000 | 20 | 0 | 0 | 100 | 200 / 200 | 1.000 | 1.00 |

Mean AUPRC is **0.9202** here and 0.905 in the paper. The information threshold at which the fitted detection probability reaches 50% is **197.6** [186.9, 208.3], compared with 249 [236, 262]. Each resample keeps both variables from a dataset together. For the product x₁x₂, the thresholds are `<56` in my calculations and `<56` in the paper.

The [counts by configuration](verification/panels/standard_sweep.csv) let readers reconstruct each rate. Changing the interaction weight ω requires separate training runs.

### False discoveries and power with knockoff+

The network for Table 10 received 3,000 updates. The paper specifies 50,000 to 60,000 steps. I tested both knockoff constructions on the same 4,800 datasets. The exact construction uses the known covariance. The other estimates it.

FDR is the mean false discovery proportion, with a value of zero for empty selections. Power measures the fraction of active variables recovered. At a 10% threshold, knockoff+ must select at least ten variables whenever it selects any. With at most eight active variables, every nonempty selection therefore contains errors.

| Active variables | Construction | Cases | Threshold | FDR | Paper | Power | Paper |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 to 8 | Exact | 3,200 | 10% | 0.0072 | 0.018 | 0.0097 | 0.04 |
| 5 to 8 | Exact | 3,200 | 20% | 0.1198 | 0.148 | 0.2028 | 0.49 |
| 5 to 8 | Estimated | 3,200 | 10% | 0.0305 | 0.015 | 0.0433 | 0.03 |
| 5 to 8 | Estimated | 3,200 | 20% | 0.2297 | 0.143 | 0.3310 | 0.48 |
| 20 | Exact | 1,600 | 10% | 0.0336 | 0.061 | 0.0649 | 0.47 |
| 20 | Exact | 1,600 | 20% | 0.1442 | 0.163 | 0.2530 | 0.64 |
| 20 | Estimated | 1,600 | 10% | 0.0706 | 0.080 | 0.1237 | 0.51 |
| 20 | Estimated | 1,600 | 20% | 0.2186 | 0.194 | 0.3321 | 0.66 |

With 20 active variables, known covariance and a 10% threshold, the network selects at least one variable on [227 of 1,600 datasets](extended/knockoff_selection_counts.csv) (14.19%). Among these nonempty selections, the mean false discovery proportion is 23.70%. Including datasets with no selection gives an FDR of 3.36%. Power also includes datasets with no selection.

### Do predicted probabilities match observed frequencies?

Tables 8 and 17 group variables by predicted probability into ten bins whose counts differ by at most one. Expected calibration error (ECE) is the weighted mean absolute difference between predicted probability and observed frequency. The maximum is the largest such difference. An ECE of 0.01 corresponds to one percentage point.

| Run | Steps | Cases | ECE | Maximum | AUPRC | Strata within ±0.05 |
|---|---:|---:|---:|---:|---:|---:|
| Reduced · large | 6,000 | 1,000 | 0.00135 | 0.00381 | 0.5818 | 10 / 10 |
| Reduced · main-0 | 4,000 | 1,000 | 0.00366 | 0.01310 | 0.5468 | 10 / 10 |
| Reduced · large | 6,000 | 10,000 | 0.00108 | 0.00672 | 0.5626 | 10 / 10 |
| Reduced · main-0 | 4,000 | 10,000 | 0.00446 | 0.01916 | 0.5317 | 10 / 10 |
| Intermediate · main-0 | 36,662 | 10,000 | 0.00346 | 0.01691 | 0.6690 | 10 / 10 |
| Main · main-0 | 80,000 | 10,000 | 0.00067 | 0.00279 | 0.6869 | 10 / 10 |

The last column counts strata defined by row count, predictor count or dependence between predictors in which the gap in every bin is at most 0.05. The paper reports an ECE of 0.0005 and an AUPRC of 0.691 for the final standard model. Here, AUPRC ranks variables across all cases together. Table 1 averages the AUPRC computed separately for each case.

Some of the final model’s 1,083,752 probabilities are tied. Reordering ties at bin boundaries can raise the maximum overall gap to 0.00320. In 10 of the [10 strata](verification/panels/final_calibration_strata.csv), the gap stays at or below 0.05 for any ordering. The [per-bin calculations](verification/panels/final_calibration_ties.csv) give the bounds. A separate check [varies the number of bins](verification/panels/final_calibration_bins.csv).

[Figure 4](verification/panels/final_reliability.csv) uses ten bins of width 0.1. From its points and error bars, I reconstructed 1,060,307 probabilities for the paper, including 46,517 active variables. My 10,000 simulations yielded 1,083,752 probabilities, including 45,447 active variables. The samples differ even with the same number of simulations. With these bins, the weighted mean error is 0.000715 here and approximately 0.000443 in the figure. Both values depend on binning and should be read separately from the ECE in Table 8.

The [remaining rows of Table 17](verification/panels/final_calibration_latent.csv) describe 16 strata defined by the simulator. The rows for zero signal, the null family and zero active variables cover the same cases. I exclude these strata from the count of 10 observable strata.

### Evaluations on OpenML data

Table 12 uses real predictors with simulated responses and known active variables. Table 13 retains the observed responses and adds predictors with no signal. Each extension keeps the reduced model’s weights and all initial test cases.

| Table | Model | Metric | Cases | Initial test | Full test | Paper |
|---:|---|---|---:|---:|---:|---:|
| 12 | Standard | AUPRC | 280 → 1,400 | 0.3687 | 0.3727 | 0.517 |
| 12 | Standard | False discovery proportion | 280 → 1,400 | 0.3489 | 0.3335 | 0.21 |
| 12 | Large | AUPRC | 280 → 1,400 | 0.4177 | 0.4198 | 0.535 |
| 12 | Large | False discovery proportion | 280 → 1,400 | 0.3031 | 0.2823 | 0.23 |
| 13 | Standard | Share of added variables among selections | 70 → 350 | 0.0333 | 0.0267 | 0.116 |
| 13 | Standard | RMSE / TabPFN | 70 → 350 | 1.4339 | 1.3859 | 1.325 |
| 13 | Large | Share of added variables among selections | 70 → 350 | 0.0464 | 0.0293 | 0.110 |
| 13 | Large | RMSE / TabPFN | 70 → 350 | 1.3867 | 1.3421 | 1.299 |

RMSE is the root mean squared error. I take the geometric mean of the case-by-case ratios of SelectPFN’s RMSE to TabPFN’s. A ratio above 1 favors TabPFN. The [detailed results](verification/panels/extended_results.csv) distinguish the initial cases from the additional ones.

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

The columns give the error ratio for each source. The [dataset-level results](verification/panels/response_pairs.csv) include errors, the number of selected variables and the variables added by permutation. Splits from the same source overlap. The intervals describe the tested splits with the weights held fixed.

### What changed on OpenML over the last training steps?

I evaluated the weights for seed 0 at 36,662 and 80,000 steps on the same data and splits. The “Change” column subtracts the intermediate value from the final one. For RMSE, it gives the geometric mean of the error ratios. A ratio below 1 means the error was lower at the end of training.

| Table | Metric | Cases | Change and 95% interval | Decreases | Ties | Increases |
|---:|---|---:|---:|---:|---:|---:|
| 12 | AUPRC | 1,400 | 0.0238 [0.0203, 0.0273] | 474 | 38 | 888 |
| 12 | False discovery proportion | 1,400 | -0.0258 [-0.0385, -0.0133] | 353 | 809 | 238 |
| 13 | Share of permuted copies among selections | 350 | 0.0562 [0.0339, 0.0785] | 8 | 298 | 44 |
| 13 | Final / intermediate RMSE | 350 | 0.9887 [0.9843, 0.9935] | 240 | 0 | 110 |

The [changes by dataset](verification/panels/openml_changes.csv) use 2,000 paired resamples. The intervals describe these splits for a single training run. Higher AUPRC means better ranking. A lower share of permuted copies can also reflect more frequent empty selections.

### Table 9 · Prediction relative to TabPFN

For each of the 144 configurations, I divide SelectPFN’s root mean squared error (RMSE), averaged over repetitions, by TabPFN’s corresponding mean. A geometric mean below 1 across these 144 ratios favors SelectPFN overall. I use 64 subset draws and eight TabPFN estimators. The table gives the number of configurations with a ratio above 1.05 and the largest ratio.

| Network | Steps | Repetitions | Ratio and 95% CI | Above 1.05 | Maximum |
|---|---:|---:|---:|---:|---:|
| Paper, standard | 80,000 | 50 | 0.946 [0.936, 0.955] | 0 / 144 | 1.039 |
| Paper, large | 120,000 | 50 | 0.950 [0.936, 0.963] | 7 / 144 | 1.229 |
| Reduced standard | 4,000 | 1 | 1.1930 [1.1673, 1.2220] | 115 / 144 | 1.7088 |
| Reduced large | 6,000 | 1 | 1.1459 [1.1252, 1.1679] | 103 / 144 | 1.5105 |
| Original batches | 7,698 | 1 | 1.0485 [1.0352, 1.0623] | 61 / 144 | 1.3891 |
| Original batches | 21,543 | 1 | 1.0035 [0.9921, 1.0139] | 24 / 144 | 1.2566 |
| Original batches | 36,662 | 1 | 0.9713 [0.9587, 0.9821] | 13 / 144 | 1.1071 |
| Original batches | 48,067 | 1 | 0.9590 [0.9452, 0.9707] | 7 / 144 | 1.0943 |
| Original batches | 80,000 | 1 | 0.9468 [0.9328, 0.9593] | 4 / 144 | 1.0596 |
| Reduced standard | 4,000 | 5 | 1.1915 [1.1653, 1.2191] | 116 / 144 | 1.5977 |
| Reduced large | 6,000 | 5 | 1.1454 [1.1249, 1.1671] | 94 / 144 | 1.4697 |
| Original batches | 80,000 | 5 | 0.9515 [0.9418, 0.9606] | 0 / 144 | 1.0353 |
| Reduced standard | 4,000 | 10 | 1.1891 [1.1631, 1.2160] | 112 / 144 | 1.5924 |
| Reduced large | 6,000 | 10 | 1.1435 [1.1241, 1.1641] | 95 / 144 | 1.4567 |
| Original batches | 80,000 | 10 | 0.9498 [0.9397, 0.9588] | 0 / 144 | 1.0290 |
| Reduced standard | 4,000 | 15 | 1.1889 [1.1631, 1.2150] | 113 / 144 | 1.5533 |
| Reduced large | 6,000 | 15 | 1.1436 [1.1244, 1.1639] | 96 / 144 | 1.4567 |
| Original batches | 80,000 | 15 | 0.9509 [0.9412, 0.9596] | 0 / 144 | 1.0347 |

Each extension includes the preceding repetitions. The intervals come from 2,000 resamples of the [144 configurations](verification/panels/table9_settings.csv). With few repetitions, the means by configuration and their maximum vary more. The [six metrics](verification/panels/table9_estimates.csv) also cover the comparison using the true active variables and the CRPS of the predictive distribution. The [per-dataset diagnostic](verification/panels/tab_prediction_pairs.csv) separately takes the geometric mean of individual ratios on the same data.

#### In which designs does SelectPFN predict better than TabPFN?

Both networks with seed 0 use the **same 2,160 datasets** and the same TabPFN predictions. For each network, I count the configurations where its mean error is strictly lower than TabPFN’s. The ratio summarizes relative errors using the geometric mean across configurations.

| Design | Datasets | Ratio at 4,000 steps | Wins at 4,000 | Ratio at 80,000 steps | Wins at 80,000 |
|---|---:|---:|---:|---:|---:|
| A | 540 | 1.2241 | 0 / 36 | 0.9862 | 23 / 36 |
| B | 540 | 1.1766 | 0 / 36 | 0.9498 | 34 / 36 |
| C | 540 | 1.1543 | 1 / 36 | 0.8931 | 36 / 36 |
| D | 540 | 1.2020 | 0 / 36 | 0.9774 | 33 / 36 |
| Overall | 2,160 | 1.1889 | 1 / 144 | 0.9509 | 126 / 144 |

The model at 4,000 steps uses smaller batches. The other follows the paper’s full schedule. Batch size, training duration and hardware change together. I could not isolate their individual effects.

### Table 9 · Cost of selection and quality of the predictive distribution

These two metrics use all **7,200 test datasets**, with 50 repetitions for each of the 144 configurations. I compute them using SelectPFN alone. The preceding comparison gives the number of repetitions shared with TabPFN.

The first ratio compares prediction error using variables selected at a threshold of 0.5 (MPM) with the error of the same network given the true active variables. A ratio of 1.10 means a 10% increase in error. The continuous ranked probability score (CRPS) compares the predictive distribution from a mixture of 64 subsets with the observed response. Lower values are better for both metrics.

| Network | Steps | MPM RMSE / true-variable RMSE | Paper | CRPS | Paper |
|---|---:|---:|---:|---:|---:|
| [Standard (reduced)](extended/comparison.csv) | 4,000 | 1.1094 | 1.087 | 1.4708 | 1.228 |
| [Standard](report/comparison.csv) | 80,000 | 1.0887 | 1.087 | 1.2386 | 1.228 |

### Table 9 · Direct comparison of the three training runs

The three networks predicted responses on the **same 4,320 datasets**, covering 30 repetitions of 144 configurations. I divide the prediction error of the first model by that of the second. A ratio below 1 favors the first.

| First model and steps | Second model and steps | RMSE ratio and 95% CI | Configurations won | Datasets won |
|---|---|---:|---:|---:|
| Colab standard · 80,000 | Reduced large · 6,000 | 0.8331 [0.8148, 0.8524] | 144 / 144 | 4,093 / 4,320 |
| Reduced large · 6,000 | Reduced standard · 4,000 | 0.9620 [0.9565, 0.9678] | 136 / 144 | 3,648 / 4,320 |
| Colab standard · 80,000 | Reduced standard · 4,000 | 0.8015 [0.7808, 0.8210] | 144 / 144 | 4,151 / 4,320 |

I first average each model’s errors within a configuration, then take the geometric mean of the 144 ratios. The intervals use 2,000 resamples of configurations. The [paired comparisons](verification/panels/prediction_training.csv) complement the comparisons with TabPFN. Network size, training duration and the amount of simulated data vary across runs. I could not isolate the effect of network size.

### Prediction on the six designs in Table 19

The least squares reference uses the true active variables. I repeated all 9,720 fits and verified the recorded errors. The comparisons use the same training data and the same 256 test rows per case. A ratio below 1 means lower prediction error for SelectPFN.

| Model | Steps | Repetitions | Cases | SelectPFN / reference RMSE | 95% interval |
|---|---:|---:|---:|---:|---:|
| Reduced standard | 4,000 | 1 | 324 | 1.1490 | 1.1236 to 1.1765 |
| Reduced standard | 4,000 | 30 | 9,720 | 1.1491 | 1.1442 to 1.1538 |
| Reduced large | 6,000 | 1 | 324 | 1.0836 | 1.0600 to 1.1077 |
| Reduced large | 6,000 | 5 | 1,620 | 1.0852 | 1.0748 to 1.0960 |
| Original batches | 7,698 | 1 | 324 | 0.9814 | 0.9584 to 1.0045 |
| Original batches | 21,543 | 1 | 324 | 0.9315 | 0.9113 to 0.9525 |
| Original batches | 36,662 | 1 | 324 | 0.9092 | 0.8878 to 0.9299 |
| Original batches | 48,067 | 1 | 324 | 0.8994 | 0.8778 to 0.9203 |
| Original batches | 80,000 | 1 | 324 | 0.8898 | 0.8676 to 0.9114 |
| Original batches | 80,000 | 30 | 9,720 | 0.8928 | 0.8889 to 0.8965 |

This supplementary summary gives the geometric mean of the ratios and an interval from 2,000 resamples of paired cases with fixed weights. The [breakdown by design and row count](verification/panels/support_prediction_pairs.csv) also reports errors divided by the noise standard deviation, as in Table 19. The paper specifies 30 repetitions per configuration.

#### How does the main training run affect results on identical test data?

Both networks with seed 0 made predictions on the same **9,720 cases** from Table 19 (30 of 30 repetitions per configuration). I divide the error of the model at 80,000 steps by that of the reduced model at 4,000 steps. A ratio below 1 favors the model at 80,000 steps.

| Predictors used | RMSE ratio | 95% interval |
|---|---:|---:|
| Each network averages over 64 subsets drawn using its inclusion probabilities | 0.7770 | 0.7744 to 0.7797 |
| Both networks receive the true active variables | 0.8016 | 0.7991 to 0.8041 |

The second row measures the remaining difference when both networks know the active variables. Batch size and training duration change together, so I could not isolate their effects. Both rows use the same 2,000 paired resamples. This [additional check by design](verification/panels/support_prediction_training.csv) adds no new simulations.

### Gaussian processes

Table 7 compares inclusion probabilities with a reference calculated by enumeration. Lower mean absolute error and higher agreement on the selected set are better.

| Reduced model on 500 cases | Steps in the paper | Mean error | Paper | Agreement | Paper |
|---|---:|---:|---:|---:|---:|
| Standard · 1,250 steps | 25,000 | 0.3995 | 0.047 | 0.1840 | 0.780 |
| Standard · 5,000 steps | 100,000 | 0.2306 | 0.037 | 0.4240 | 0.820 |
| Large · 4,000 steps | 80,000 | 0.2518 | 0.028 | 0.3840 | 0.846 |

[Results by training duration](verification/panels/gp_schedules.csv). The initial tests use 500 cases. I report extensions to 2,000 cases separately.

The following results cover all 2,000 cases in the test protocol. The training target remains 16,000 cells per update.

| Model | Steps | Mean error | Agreement | Agreement when the reference selects at least one variable |
|---|---:|---:|---:|---:|
| Standard | 1,250 | 0.3981 | 0.1890 | 0.0000 |
| Standard | 5,000 | 0.2360 | 0.4115 | 0.3718 |
| Large | 4,000 | 0.2567 | 0.3645 | 0.3231 |
| Standard | 25,000 | 0.1502 | 0.5885 | 0.5364 |

#### Table 7 · Standard network with batches of 16,000 cells

Steps 25,000 and 100,000 correspond to two evaluations of the same training run. Only the first evaluation is available.

The 95% intervals describe variation across test datasets. Agreement requires recovering exactly the set of variables with inclusion probabilities above 0.5 in the exact reference. The measure away from the threshold retains datasets where every reference probability is at least 0.1 from that threshold. The random reference redistributes the observed errors across variables and draws their signs at random.

| Steps | Metric | Datasets | Estimate and interval | Paper |
|---:|---|---:|---:|---:|
| 25,000 | Absolute error in inclusion probabilities | 2,000 | 0.1502 [0.1438, 0.1568] | 0.047 [0.046, 0.049] |
| 25,000 | Agreement on the selected set | 2,000 | 0.5885 [0.5670, 0.6110] | 0.780 [0.762, 0.799] |
| 25,000 | Agreement away from the threshold | 1,709 | 0.6793 [0.6571, 0.7016] | 0.875 [0.860, 0.891] |
| 25,000 | Agreement of the random reference | 2,000 | 0.6955 [0.6755, 0.7165] | 0.832 [0.816, 0.848] |
| 25,000 | Excess log loss | 2,000 | 0.1007 | 0.036 |

Each test dataset counts once. A miss is a variable selected by the exact reference and omitted by the network. An addition is the reverse. The reference is the set selected by enumeration, which can differ from the active variables in the simulation.

| Steps | Exact agreement | Misses only | Additions only | Both | Total |
|---:|---:|---:|---:|---:|---:|
| 25,000 | 1,177 | 515 | 213 | 95 | 2,000 |

The [comparison with the paper](compare/index.html#gp) and the [Table 7 report](gp-compact/index.html) use the same exact reference as the [paired comparisons between schedules](verification/panels/gp_schedule_pairs.csv). Smaller batches limit the amount of training data processed at each step.

How much does exact agreement change on the same 2,000 datasets? I report differences in percentage points. The 95% intervals come from resampling paired datasets.

| Comparison | Steps | Change in agreement | 95% interval |
|---|---:|---:|---:|
| Two training runs | 1,250 → 25,000 | +39.95 | [37.55, 42.50] |

## How closely do the numbers agree?

- The reduced protocol provides **848 of 848 estimates**. Of these, 36 match the published rounding or inequality. Of the 834 estimates with all associated statistics available, 30 also match on those statistics.
- At the original scale, **49 of 436 fully comparable estimates** agree on all associated statistics. These results include reference methods. Counts overlap across protocols.
- The 848 estimates include results repeated across tables. I track sample sizes separately. Agreement after rounding does not establish exact agreement before rounding.
- The [public sources](verification/public_material.json) I consulted do not provide the author’s weights or the exact simulation hashing convention. The draw of the network weights for design D remains unknown. The text and Table 20 report different bounds for the same comparison with LinearPFN, 0.054 and 0.053.

## Budget and resuming work

As of 2026-12-29 at 07:05 UTC, the log recorded 19 released sessions. Connection times and rates imply an estimated use of **99.14 units** out of the 150 authorized. To stay within the cap, I count **99.77 units** after also accounting for the change in the available balance. After setting aside 8 units, I estimate the [available budget](verification/a100/allowance.json) at 42.23 units.

1. To recompute the results without training, open the [CPU notebook](../docs/notebooks/archive/SelectPFN_Replay.ipynb) in Colab with **SelectPFN-records.zip** from the same release.
2. To reproduce the reduced protocol, use the [budget notebook](../docs/notebooks/SelectPFN_Budget.ipynb). Check the rate and remaining time before using paid resources.
3. Training of the standard model is complete. The final evaluations use the weights at step 80,000. The [small-batch notebook](colab/SelectPFN_Continue.ipynb) covers the separate branch that started at step 48,067. I archive weights separately from measurements.
4. The [L4 notebook for Table 6](colab/omega/SelectPFN-omega-L4-30ba695c1062.ipynb) trains the variants in the planned order with the `compact` profile. Before starting, set the number of models, maximum duration and overall session cap. Disconnect the GPU after retrieving the checkpoints.

## Detailed coverage

| Model | Verified updates | Reduced target |
|---|---:|---:|
| main-0 | 4,000 | 4,000 |
| main-1 | 4,000 | 4,000 |
| main-2 | 4,000 | 4,000 |
| large | 6,000 | 6,000 |
| ablation | 4,000 | 4,000 |
| omega-00-0 | 2,000 | 2,000 |
| omega-01-0 | 2,000 | 2,000 |
| omega-01-1 | 2,000 | 2,000 |
| omega-03-0 | 2,000 | 2,000 |
| omega-03-1 | 2,000 | 2,000 |
| omega-12-0 | 2,000 | 2,000 |
| omega-12-1 | 2,000 | 2,000 |
| omega-30-0 | 2,000 | 2,000 |
| omega-30-1 | 2,000 | 2,000 |
| knockoff | 3,000 | 3,000 |
| gp | 5,000 | 5,000 |
| gp-large | 4,000 | 4,000 |

The [evaluation ledger](budget/report/panel_coverage.csv) lists completed and outstanding cases by study and method. The [full comparison](compare/results.csv) retains unrounded results, sample sizes and missing measurements.
