# SelectPFN · Why use both Colab and a Mac?

[Why do the results differ from the paper?](ECARTS.md)

**The standard model with seed 0 completed 80,000 updates and all nine evaluation series.** I used its weights to revisit several questions from the paper. What each comparison shows depends on the number of cases tested and the simulation choices. The large network, the other seeds and the specialized models each require separate training runs.

This guide describes the computing choices as of 28 December 2026. See the [verified counters](CHECKPOINT.md), [results report](output/BILAN.md) and [comparison with the paper’s tables](output/compare/index.html) for updates.

## What do the 50,990 evaluations count?

A single simulation can test ranking, exact recovery and prediction. The table counts one evaluation per use within a series. Reading from top to bottom, the third column counts datasets that appear for the first time.

| Standard model test | Evaluations | New datasets with fingerprints | New prediction tests |
|---|---:|---:|---:|
| Main ranking test | 7,200 | 7,200 | — |
| Ranking with 20 predictors | 2,400 | 2,400 | — |
| Exact recovery across six designs | 9,720 | 5,400 | — |
| Interaction detection | 3,000 | 2,740 | — |
| Probability calibration | 10,000 | Counted separately | — |
| OpenML with simulated responses | 1,400 | 1,400 | — |
| OpenML with observed responses | 350 | 350 | 350 |
| Prediction on the main grid | 7,200 | 0 | 7,200 |
| Prediction across six designs | 9,720 | 0 | 5,400 |
| **Total** | **50,990** | **19,490** | **12,950** |

The 10,000 calibration tasks have separate identifiers and lack comparable fingerprints, so I count them separately. The 12,950 prediction tests use datasets already counted in the third column. In particular, Tables 9 and 19 share 4,320 tests. Each method common to both tables has identical recorded errors on those tests.

The [overlap check](output/verification/standard_overlap.csv) verifies that inputs, inclusion probabilities and decisions agree on every shared dataset. For shared prediction cases it also checks fingerprints of the test rows and the prediction errors. To repeat the check from the project root, run `python -m scripts.standard_overlap path/to/SelectPFN-records.zip`.

## Training steps, training runs and evaluations

Consider a table with 100 rows and 50 predictors, five of which influence the response. The simulator knows which five matter. The network learns to identify them and predict the response for new rows. Each training step groups several simulated tables into one batch, combines the losses for both objectives and updates the network parameters once.

In this example, each table contains 5,000 cells. A target of 350,000 cells gives 70 tables per step, compared with about 3 at a target of 16,000. The actual count depends on the simulated dimensions. A single table that exceeds the target stays intact.

After training, I freeze the weights. For each new table, the network returns an inclusion probability per variable. I select variables with probabilities **strictly above 0.5**. I can also draw 64 subsets according to those probabilities and average their predictions. Evaluation leaves the training step count unchanged.

## Which computations directly test the published results?

| Task | Contribution to the reproduction |
|---|---|
| Train the standard model with seed 0 on Colab | Run 80,000 updates with batches comparable in size to the paper’s. Restore weights, optimizer state and counters between sessions. |
| Evaluate the Colab weights on the Mac | Measure performance with the weights held fixed. Hardware differences can slightly affect numerical rounding. |
| Compute baselines and exact references | Reuse the measurements across models evaluated on the same datasets. For example, the least squares reference in Table 19 is independent of the network. |
| Run reduced training schedules on the Mac | Check the procedure, assess sensitivity to reduced training and cover variants that would be too costly at the original scale. Keep these weights separate from the Colab weights. |
| Evaluate the reduced models on more datasets | Reduce measurement uncertainty for the same weights. More test data cannot compensate for less training. |

The Mac uses electricity, memory, CPU time and GPU time without consuming Colab units. When local jobs compete for resources, evaluations of the weights trained at the paper’s scale and baseline methods take priority.

## Training schedules

The standard model has 6 layers of width 128 and 4 attention heads. The large network has 8 layers of width 256 and 8 heads. The reduced runs retain the same network sizes. The seed controls initialization and simulation draws, among other things. Each seed defines a separate training run.

| Model family | Networks | Reference steps per network | Reduced steps per network |
|---|---:|---:|---:|
| Standard, seeds 0, 1, 2 | 3 | 80,000 | 4,000 |
| Large network | 1 | 120,000 | 6,000 |
| Modified mixture without the pure interaction family | 1 | 80,000 assumed | 4,000 |
| Pure interaction frequency | 9 | 40,000 | 2,000 |
| Variable selection with knockoff+ | 1 | 50,000 to 60,000 | 3,000 |
| Gaussian process, standard network | 1 | 25,000 then 75,000 more | 1,250 then 3,750 more |
| Gaussian process, large network | 1 | 80,000 | 4,000 |

The [reference plan](output/budget/training.csv) uses 350,000 cells within the appendix’s range of 300,000 to 400,000, and 60,000 steps for knockoff+. These choices give a total of **1,040,000 updates**. The 17 reduced runs total 52,000 updates with a target of 16,000 cells each. For the standard model with seed 0, the planned simulations use 110,467,899 cells compared with 27,999,116,703, or **0.395%** of the reference volume. Elapsed time also depends on the table dimensions and the hardware.

The [17 reduced models](output/verification/models-budget.json) reached their combined target of 52,000 updates. Their logs record 346,651 simulated tasks and 1,377,802,804 cells according to the counters for each experiment. The [restore check](output/verification/resume-budget.json) covers all 17 saved states. Performance evaluations follow a separate schedule.

An additional Gaussian process run keeps the 100,000-step target with 16,000 cells per batch to study the effect of longer training. Two checkpoints from the same network count as one training run. GPU speed trials, earlier trials with capped dimensions and the small-batch branch starting at step 48,067 remain separate.

## Tables 1 to 3 and 15 · How much does the large network gain?

On the **same 7,200 simulations**, the large network’s AUPRC exceeded the standard model’s by **0.0329** under the reduced schedules, with a paired 95% interval of 0.0314 to 0.0344. The paper reports a gain of **0.017** [0.016, 0.018]. Both comparisons favor the large network. Because network size and training length change together, I cannot isolate the effect of size.

| Metric | Datasets | Reduced standard at 4,000 steps | Reduced large at 6,000 steps | Paper, standard | Paper, large |
|---|---:|---:|---:|---:|---:|
| Table 1 AUPRC | 7,200 | 0.6123 | 0.6452 | 0.754 | 0.771 |
| Table 1 exact recovery | 7,200 | 0.83% | 2.86% | 19.2% | 21.5% |
| Table 3 AUPRC with 20 predictors | 2,400 | 0.8323 | 0.8592 | 0.916 | 0.923 |

The [results on the complete grid](output/extended/comparison.csv) include the first 720 and 240 datasets from the [initial comparison](output/budget/report/comparison.csv). The first row measures ranking quality. The second requires selecting all relevant variables and no others. The standard model trained for **80,000 steps on Colab** achieved 0.7975 and 24.47% on the 7,200 datasets. A comparison of both architectures under the paper’s conditions would require training the large network for 120,000 steps at the original batch size.

## Tables 4 and 18 · Which variables does the model recover together?

A trial succeeds if the variables with inclusion probability above 0.5 exactly match those used to simulate the response. Across the **9,720 datasets** in Table 18, the [standard model at 80,000 steps](output/verification/panels/standard_support.csv) succeeded 4,177 times (42.97%). The [large network at 6,000 steps](output/extended/comparison.csv) succeeded 1,002 times (10.31%) and the standard model at 4,000 steps succeeded 658 times (6.77%). Of the two reduced models, only the large one succeeded in 487 cases and only the standard one in 143.

Table 4 details six groups of 540 datasets each. The three middle columns count exact recoveries. The paper reports rounded percentages.

| Design and rows | Standard at 80,000 | Standard at 4,000 | Large at 6,000 | Paper, standard at 80,000 | Paper, large at 120,000 |
|---|---:|---:|---:|---:|---:|
| C · 300 | 62 | 0 | 0 | 7% | 15% |
| C · 800 | 167 | 0 | 0 | 24% | 41% |
| D · 300 | 170 | 1 | 9 | 2% | 4% |
| D · 800 | 333 | 6 | 61 | 23% | 36% |
| L10 · 300 | 157 | 0 | 7 | 28% | 33% |
| L10 · 800 | 283 | 2 | 45 | 53% | 59% |

A zero here can hide partial detection. On design C with 800 rows, the reduced large network found both variables in the sine term on 4 datasets and just one on another 33. It never selected exactly the six relevant variables. The standard model at 80,000 steps found the pair on 191 datasets and recovered the exact set on 167. Table 6 studies this pair on a different grid.

## Tables 15 and 20 · Which differences remain significant?

At 80,000 steps the standard model had higher mean AUPRC than each of the twelve methods compared on the same 7,200 datasets and the three methods compared on the same 2,400 datasets. The Holm adjustments cover larger families of 27 and 8 tests. Some require the large network trained on the original schedule.

I can [bound the adjusted p-values](output/verification/holm-80000/README.md) by allowing the missing results to take any possible value. Of the 15 tests involving the standard model, 13 must display the same `<1e-300` as in the paper. For LinearPFN and DART with 20 predictors, even the upper bound falls below the published value. The two comparisons with TabPFN using permutation or SHAP remain incomplete. I excluded these bounds from the count of reproduced results.

### What do the available TabPFN ranking comparisons show?

Table 9 evaluates predictions. In Tables 15 and 20, TabPFN ranks variables. Permutation importance measures the increase in error after shuffling one column. SHAP estimates each variable’s contribution to the predictions. For each dataset I subtract the AUPRC of that ranking from SelectPFN’s AUPRC. The [paired differences](output/verification/panels/importance_pairs.csv) cover all four designs.

| Ranking method | Datasets used / paper | TabPFN estimators | Difference at 4,000 steps | Difference at 80,000 steps and 95% CI | Paper difference |
|---|---:|---:|---:|---:|---:|
| Permutation | 144 / 1,440 | 1 of 8 | −0.0163 | +0.1696 [0.1409, 0.1978] | +0.147 |
| SHAP | 48 / 960 | 8 of 8 | −0.0595 | +0.0387 [0.0196, 0.0590] | +0.090 |

The final model ranked better in 111 of 144 cases for permutation and 28 of 48 for SHAP. It tied in 28 and 16 cases, respectively. Each test covers one repetition of every setting. The intervals use 2,000 paired resamples and do not measure the effect of going from one estimator to eight. These estimates remain separate from the paper’s Holm adjustments.

### How much does increasing the number of estimators from one to eight help?

For the **48 settings with 50 predictors** in Table 15, the [eight-estimator comparison](output/verification/panels/permutation_ensemble.csv) uses exactly the same datasets, row splits and permutations as the first repetition. TabPFN’s AUPRC rose from 0.7457 to 0.7781. The paired gain was **0.0324** [0.0066, 0.0611].

The standard model trained for 80,000 steps achieved 0.8935 on these datasets, an advantage of **0.1154** [0.0760, 0.1595] over TabPFN with eight estimators. It won 31 comparisons, tied 14 and lost 3. The paper’s estimate of 0.147 also covers 200 and 500 predictors, with ten repetitions per setting.

## Tables 1 and 16 · Why examine design D separately?

In design D, a network fixed before simulation transforms eight variables into a signal. Its weights belong to the data generator and are independent of the weights SelectPFN learns during training. The public materials do not include the author’s weights for D.

[After 80,000 updates](output/verification/main-80000/README.md), AUPRC across the 7,200 datasets was **0.7975** [0.7921, 0.8028] versus **0.754** [0.748, 0.759] in Table 1. Designs A, B and C together gave 0.7933. Design D gave 0.8100. Of the 0.0439 gap estimated from Figure 1, D accounts for about **0.0331**. The rounded entries in the tables put this contribution between 0.0312 and 0.0337.

At the intermediate checkpoint of 48,067 steps, the 5,400 cases from designs A, B and C had a combined AUPRC of **0.7799**, close to the **0.7790** read from Figure 1. The 1,800 cases from design D gave **0.7982** versus approximately **0.6774**. Each design carries one quarter of the weight, so D contributes about **0.0302** to the overall gap of **0.0309**. The [breakdown by design and checkpoint](output/verification/panels/main_designs.csv) separates readings from the plot from bounds derived from the paper’s rounding.

To assess sensitivity, I evaluated the same SelectPFN weights with **65 response networks**. In the main study, each network generated responses for 72 datasets with identical predictors and standardized noise. At 36,662 steps, AUPRC was 0.7946 with the original generator and averaged 0.6886 across the other 64. Two of the 64 draws exceeded the original. The [sensitivity check](output/verification/panels/design_D_sensitivity.csv) repeats this procedure separately at each checkpoint. The main comparison retains the original generator and all four designs.

With the [final weights](output/verification/panels/design_D_paired.csv), AUPRC on the same 72 design D cases was **0.8071** for the original generator and averaged **0.7017** over the 64 alternative draws. Two of the 64 exceeded the original. Including the 216 cases from A, B and C in the first two repetitions, AUPRC across all four designs was 0.8028 with the original draw and averaged 0.7765 over the alternatives. For every one of the 64 draws, the overall score increased between steps 36,662 and 80,000. On this subset, the gain from continued training was consistent across generators even though the score itself varied.

### How does changing the generator affect exact recovery?

With 800 observations, the final model found all active variables without false positives in **333 of 540 design D datasets** (61.7%). The paper reports 23%. To assess sensitivity to the generator, I used the first two repetitions of each of the 18 settings, giving 36 datasets. Each draw changed the response network while keeping the predictors and standardized noise fixed for each dataset.

The original generator gave 12 successes out of 18 in each repetition, or **24 out of 36**. The other 64 generators averaged **9.5 successes out of 36** (26.4%), ranging from 0 to 25. Three of the 64 draws matched or exceeded the original 24 successes. The [results for 100, 300 and 800 observations](output/verification/panels/design_D_recovery.csv) give counts per draw. All 64 draws reuse the same 36 datasets at each size. The proximity of their mean to the paper’s 23% does not identify the author’s weights.

### Can numerical precision explain the gap?

I evaluated the same final weights on the same data in single precision (FP32) and reduced precision (BF16) on the Apple GPU. This check isolates inference after training. It cannot tell us what would happen if the model were retrained in FP32.

| First repetition of each setting | FP32 AUPRC | BF16 AUPRC | Selection decisions that differed |
|---|---:|---:|---:|
| 144 main study cases | 0.810758 | 0.810700 | 14 / 36,000 |
| 48 cases with 20 predictors | 0.926585 | 0.926569 | 1 / 960 |

The [BF16 probabilities](output/verification/precision/main-0-80000-mlx/summary.csv) exactly match the original computation for these 192 datasets. On the 48 smaller datasets the [FP32 comparison between CPU and GPU](output/verification/precision/main-0-80000-mlx/cpu.json) gave the same 960 decisions. Average AUPRC changed little with inference precision in this sample. The [choice of integration rule](output/verification/precision/main-0-80000-mlx/integration.csv) had a larger effect. Across the 144 cases, linear interpolation in BF16 gave 0.804942, compared with 0.810700 using average precision, the measure used throughout the comparisons.

## Table 6 · Effect of interaction frequency

The [standard model at 80,000 steps](output/verification/sweep-80000/README.md) provides the reference row for this reproduction. On 100 datasets with 800 observations and a signal-to-noise ratio of 5, it selected both variables in the sine term on 94 datasets, one on three datasets and neither on three. This gives (2 × 94 + 3) / 200, or 95.5% individual detection versus 97% in the paper. On all 100 datasets with 1,000 observations and a signal-to-noise ratio of 20, the model found both variables.

Both settings above have a strong signal. To estimate the detection threshold, I fit a curve across all 30 settings. The threshold is the information level at which either member of the pair has an even chance of selection. I obtained **197.6 versus 249** in the paper. The axis scaling accounts for little of the difference. Using the mean coefficient inferred from the [horizontal coordinates of Figure 3](reference/figure3_counts.csv) would give 198.3. The main estimate uses the theoretical coefficient.

One family of training tasks requires identifying variables that affect the response only through their interaction. The parameter ω sets this family’s weight in the training mixture. None of the nine variants trained for 2,000 steps selected x₃ or x₄ in either highlighted setting, even after extending the test to 100 repetitions per setting. This motivated another series at 40,000 steps with the same reduced target of 16,000 cells. I report the two schedules separately.

The [counts by pair and setting](output/extended/omega_sweep_counts.csv) allow both detection thresholds to be recomputed. For all nine networks at 2,000 steps, the detection curve for x₃ and x₄ stayed below 50% across the grid. For x₁ and x₂, three networks reached this level. At ω = 30%, the two seeds gave thresholds of 148.9 and 3,758.3, compared with less than 56 for both in the paper. At this training length a single seed gives little reliable evidence about the effect of the weight.

I fixed the order before inspecting the results of the new series. For seed 0, I started with 0% and 30% to compare the extremes, followed by 12%, 3% and 1%. For seed 1, the planned order was 30%, 12%, 3% and 1%. Each run starts from a fresh initialization without reusing another network’s trained weights. Initial weights are identical for a given seed. The compute limit may leave some models unfinished.

The [simulation plan](output/verification/omega_plan.csv) gives the expected volume **per network** over 40,000 updates. For each seed at each step, the two schedules draw identical row and column counts. The batch target determines how many datasets of that shape are simulated. The reference counts below come from my simulator because the author did not publish step-by-step logs.

| Seed | Datasets at 16,000 cells | Datasets at 350,000 cells | Simulated cells at a target of 16,000 | Share of reference volume |
|---|---:|---:|---:|---:|
| 0 | 241,294 | 5,164,533 | 1,073,835,634 | 7.67% |
| 1 | 238,793 | 5,105,154 | 1,092,233,687 | 7.80% |

The target ratio of 16,000 / 350,000 is 4.57%. The planned volume is higher because each batch includes at least one complete table. For seed 0, a single table exceeds 16,000 cells at 10,737 steps. The [breakdown by phase](output/verification/omega_phases.csv) shows how this happens as the maximum number of predictors increases from 50 to 200 and then 500. These volumes do not predict runtime or billed units.

Setting ω = 0 redistributes the interaction weight across the other six families while preserving their relative proportions. The ablation in Table 1 also changes those proportions and how some effects are simulated. These are separate experiments.

Each completed network is evaluated on the same 3,000 datasets, covering 30 settings with 100 repetitions each. The comparisons cover variable ranking by AUPRC, the two 50% detection thresholds and the proportion of x₃ and x₄ selected at the sample size and signal-to-noise pairs (800, 5) and (1,000, 20). For the latter measures I count separately the cases in which neither, one or both probabilities exceed 0.5. Dataset fingerprints and active indices must match before comparison.

Keeping 40,000 steps makes it possible to study the role of training length. Smaller batches reduce the number of simulated tasks. Differences from the paper may also reflect simulator choices and numerical precision.

## Table 7 · How closely do small batches reproduce the reference selection?

This experiment simulates Gaussian processes with few predictors. Enumerating all possible subsets gives the exact inclusion probability of each variable. The network predicts these probabilities in a single pass. Agreement requires recovering **the entire set** selected at the 0.5 threshold.

The paper reports two results for the standard network. Agreement reaches **78.0% at 25,000 steps** and **82.0% at 100,000 steps**. The 84.6% result comes from a different architecture, the large network trained for 80,000 steps.

My [evaluation at 25,000 steps](output/compare/index.html#gp) used 261,959 training tables and all 2,000 test cases. Agreement reached **58.85%** with a 95% interval of 56.70% to 61.10%. The gap relative to the paper at the same step was 19.15 percentage points. The model at 1,250 steps never selected any variable and achieved 18.9% agreement. On the same 2,000 datasets, the [gain between the two runs](output/verification/panels/gp_schedule_pairs.csv) was 39.95 percentage points, with a 95% interval of 37.55 to 42.50 points. This interval measures variation across test datasets. It excludes variation across training runs.

At 25,000 steps, the network matched the reference set exactly on 1,177 datasets. Of the 823 disagreements, [515 involved only omissions, 213 only additions and 95 both](output/verification/panels/gp_schedules.csv). The reference consists of the variables selected by exact enumeration at the 0.5 threshold. They may differ from the variables that generated the dataset.

Excess log loss relative to exact prediction was 0.1007 at 25,000 steps versus 0.036 in the paper. The [breakdown on the same 2,000 datasets](output/verification/panels/mixture_compact_25k.csv) replaces four parts of the exact calculation in sequence.

| Successive change | Mean change in loss |
|---|---:|
| Draw each variable independently using its exact inclusion probability | +0.00019 |
| Use the network’s inclusion probabilities | +0.03728 |
| Replace the exact mixture average with 64 draws | +0.00093 |
| Replace the exact conditional predictions with the network’s predictions | +0.06233 |

This diagnostic depends on the order of the replacements. For this model, the largest contributions come from errors in inclusion probabilities and conditional predictions. The [comparison of training schedules](output/verification/panels/gp_schedule_pairs.csv) uses the same cases and estimates uncertainty through paired resampling.

## Tables 8 and 17 · How reliable are the predicted probabilities?

The model assigns each variable a probability of being active. I sort the probabilities from 10,000 simulations into ten bins of nearly equal size. Within each bin I compare the mean probability with the observed proportion of active variables. Expected calibration error (ECE) weights the absolute gaps by the number of variables in each bin.

| Standard model at 80,000 steps | Paper | This reproduction |
|---|---:|---:|
| Weighted mean absolute error | 0.0005 | 0.000673 |
| Largest gap across the ten bins | 0.0034 | 0.002788 |
| AUPRC pooled over all variables | 0.691 | 0.686950 |
| Observable groups within the 0.05 tolerance | 10 / 10 | 10 / 10 |

All [ten observable groups](output/verification/panels/final_calibration_strata.csv) meet the tolerance, even when tied scores change order at bin boundaries. The [tie check](output/verification/panels/final_calibration_ties.csv) gives a maximum possible gap of 0.003204 overall and 0.015827 for the most sensitive group.

The [other sixteen rows of Table 17](output/verification/panels/final_calibration_latent.csv) use information known to the simulator. On the 364 datasets without signal, the largest gap reaches 0.1512 versus 0.183 in the paper. The zero-signal, null-family and empty-support rows refer to the same datasets.

The points in [Figure 4](output/verification/panels/final_reliability.csv) group variables into intervals of width 0.1. I reconstructed 1,060,307 variables, including 46,517 active ones. My independent sample contains 1,083,752 variables, of which 45,447 are active. The two samples thus differ in composition despite having the same number of simulated datasets. The per-dataset average in Table 1 answers a different question.

## Table 9 · How do the prediction errors compare?

I evaluated the model at 80,000 steps and TabPFN with eight estimators on identical data. The table shows how the comparison changes as I add repetitions in each of the 144 settings. Each row includes the preceding row’s datasets, so the estimates are dependent.

| Repetitions | Shared datasets | SelectPFN / TabPFN RMSE and 95% CI | Settings favoring SelectPFN | Maximum ratio |
|---:|---:|---:|---:|---:|
| 1 | 144 | 0.9468 [0.9328, 0.9593] | 107 / 144 | 1.0596 |
| 5 | 720 | 0.9515 [0.9418, 0.9606] | 123 / 144 | 1.0353 |
| 10 | 1,440 | 0.9498 [0.9397, 0.9588] | 128 / 144 | 1.0290 |
| 15 | 2,160 | 0.9509 [0.9412, 0.9596] | 126 / 144 | 1.0347 |

The paper reports 0.946 [0.936, 0.955] and a maximum of 1.039 over 7,200 datasets. The [per-setting results](output/verification/panels/table9_settings.csv) allow the [estimates by repetition count](output/verification/panels/table9_estimates.csv) to be recomputed.

The [direct comparison of training runs](output/verification/panels/prediction_training.csv) uses the same data for three networks. The denominator of each ratio is the error of another SelectPFN network. These comparisons can cover more datasets because they are independent of TabPFN’s progress.

The paper compares SelectPFN and TabPFN in 144 settings. Each setting fixes the design, row count, predictor count, correlation and signal-to-noise ratio. Within each setting I average errors over repetitions for each method separately. I divide SelectPFN’s mean by TabPFN’s. I then compute the geometric mean of these **144 ratios** and its 95% interval across settings. A ratio below 1 favors SelectPFN.

Both methods use identical training and test data. Each complete repetition adds 144 pairs. The paper uses 50 repetitions per setting, giving 7,200 pairs. The intermediate comparisons retain all 144 settings with fewer repetitions. The maximum ratio and the count of ratios above 1.05 are particularly sensitive to this reduction.

The [per-dataset diagnostic](output/verification/panels/tab_prediction_pairs.csv) takes the geometric mean of the individual ratios directly. With one repetition the two point estimates coincide. With several repetitions the ratio of means can differ from the mean of ratios. The comparison with Table 9 uses the ratio of means within each setting.

The [results by network and repetition count](output/verification/panels/table9_estimates.csv) use only datasets shared by SelectPFN and TabPFN. I check the training and test data for each pair and keep the initial datasets in every extension. Two additional measures use all datasets completed by SelectPFN independently of TabPFN. The first compares the error using variables selected at the 0.5 threshold with that of the same network given the true active variables. The second, the continuous ranked probability score (CRPS), evaluates the predictive distribution over 64 subset draws.

The [check of regenerated simulations](output/verification/prediction_identity.json) covers all 7,200 datasets for the reduced standard model, or 1,843,200 test rows. Selection and prediction use the same inclusion probabilities for each dataset. I compared all 1,800,000 values individually. This check covers my own data and seeds. The fingerprints of the author’s simulations remain unknown.

On the [first 144 datasets](output/verification/prediction-144/table9_settings.csv), at step 48,067, the [overall ratio](output/verification/prediction-144/table9_estimates.csv) was 0.9590 with a 95% interval of 0.9452 to 0.9707. Seven of the 144 settings exceeded 1.05, with a maximum of 1.0943. The paper reports 0.946, no exceedances and a maximum of 1.039 after 80,000 steps and 50 repetitions. The report distinguishes this checkpoint from the evaluations at 80,000 steps and gives the number of completed repetitions.

## Tables 12 and 13 · What do the four OpenML datasets tell us?

Table 12 preserves the correlations between predictors from four real datasets and simulates responses from variables chosen in advance. The true set of relevant variables is therefore known for all 1,400 datasets. This allows me to measure ranking quality and the false discovery proportion.

The [standard model](output/verification/openml-80000/README.md) achieved 0.5658 AUPRC versus 0.517 in Table 12 and a false discovery proportion of 24.35% versus 21%. On the same 1,400 datasets, going from 36,662 to 80,000 steps increased AUPRC by 0.0238 [0.0203, 0.0273] and reduced the false discovery proportion by 2.58 percentage points.

Table 13 also retains the observed responses. I add copies of columns with their rows shuffled. I can count how many copies the model selects, but the truly relevant original variables are unknown. An empty selection has a copy proportion of zero. A conservative model may therefore score well on this criterion while missing useful variables.

Each evaluation below covers 350 splits. The first four rows use the same reconstructed splits.

| Model | Steps | Empty selections | Mean share of permuted copies among selected variables | RMSE / TabPFN |
|---|---:|---:|---:|---:|
| Reduced standard, seed 0 | 4,000 | 119 / 350 | 2.67% | 1.3859 |
| Reduced large network | 6,000 | 112 / 350 | 2.93% | 1.3421 |
| Intermediate standard | 36,662 | 86 / 350 | 3.50% | 1.2411 |
| Final standard | 80,000 | 48 / 350 | 9.12% | 1.2270 |
| Paper, standard | 80,000 | — | 11.6% | 1.325 |
| Paper, large | 120,000 | — | 11.0% | 1.299 |

The ratio of 1.2270 [1.1825, 1.2738] corresponds to a prediction error 22.70% higher than TabPFN’s on a geometric mean basis. The final standard model had lower error than TabPFN on 66 splits. Its error ratio was 2.8164 on Tecator and 1.0065 on Topo 2.1. The calculation retains all four sources. Selecting variables at 0.5 and averaging predictions over 64 draws answer different questions.

The [test data check](scripts/response_identity.py) compares training and test fingerprints before computing error ratios. Of the 350 TabPFN results, 232 already had both fingerprints. I recomputed the other 118 with eight estimators. Their errors matched the saved values exactly. These checks do not add any cases to the reported counts.

## How did I train the standard model on Colab?

The standard model with seed 0 finished training on an L4. The [verified log at step 80,000](output/verification/colab-main-0-paper-80000.json) records 1,885,314 parameters. The model learns from tables simulated on the fly. The selection branch compares its probabilities with the known set of relevant variables. The prediction branch sees the selected columns and learns to assign high probability to the test responses. Training gives equal weight to the two losses. After the first 10% of training, the network also uses subsets drawn according to its own inclusion probabilities.

I used AdamW with a learning rate that increased to 0.0003 over 1,600 steps and then followed a cosine decay. The predictor cap increased from 50 to 200 and then 500. On the L4, five worker processes prepared the data in advance. Large batches could be processed in chunks before a single weight update. Each restart also restored the optimizer state.

| Steps covered by this export | GPU | Mixed precision | Updates |
|---|---|---|---:|
| 1 to 36,662 | A100 | BF16 | 36,662 |
| 36,663 to 48,067 | T4 | FP16 | 11,405 |
| 48,068 to 80,000 | L4 | BF16 | 31,933 |

The [final counters](output/verification/stream_check.csv) confirm that the generator produced the planned 10,320,375 tables and 27,999,116,703 cells. The paper reports an RTX 4090 and BF16. Changing hardware and switching to FP16 on the T4 can affect rounding and the sequence of weight updates. The [GPU measurements by phase](output/verification/a100/production.csv) give the training times.

The [230 metrics centered on the standard model](output/verification/standard_scope.csv) span 16 tables. Of these, 174 can be computed without a competing method, 39 require paired comparisons and 17 also require the entire family of tests for the Holm adjustment. These counts include metrics repeated across tables. They describe the scope of the tests and say nothing about numerical agreement.

## The paper’s 20 tables

Unless otherwise stated, the counts below are **targets per model**. The [test inventory](output/budget/jobs.csv) and [extended coverage](output/extended/coverage.csv) give the actual counts. Some tables use the same observations.

| Tables | Research question | Reconstructed experiment |
|---|---|---|
| 1, 2, 15, 16 · Figure 1 | Does SelectPFN rank relevant variables higher than other methods do? | 144 settings × 50 simulations, giving 7,200 datasets. Measure ranking, recall, false discovery proportion and exact recovery. Compare methods on the same datasets using 95% intervals, the Wilcoxon test and the Holm adjustment. Table 2 repeats part of Table 15. |
| 3 and 20 | How much of the advantage remains with 20 predictors? | 48 settings × 50 repetitions, giving 2,400 datasets, including a comparison with LinearPFN. The paper limits the TabPFN SHAP comparison to 960 datasets. |
| 4 and 18 · Figure 2 | Does the model find **all** the relevant variables without selecting any others? | Six designs, 100, 300 or 800 rows, three predictor counts, three correlations, two signal-to-noise ratios and 30 repetitions, giving 9,720 datasets. Table 4 summarizes selected rows of Table 18. |
| 5 | Does the training mixture matter? | Retrain the standard model without the pure interaction family or the weak-effect regime, always including main effects in the pairwise interaction family. Compare rankings and detection in design C. Several factors change together. |
| 6 · Figure 3 | How often must pure interactions appear in training for the model to detect them? | Weights of 0%, 1%, 3%, 12% and 30%. One seed at 0%, two for each other weight. For each of the nine models, 6 sample sizes × 5 signal-to-noise ratios × 100 datasets, giving 3,000. Estimate the information level at which detection reaches 50%. |
| 7 | How close are the network’s probabilities to exact Bayesian probabilities? | 2,000 Gaussian process tasks with 6 to 12 predictors. Enumerate possible subsets and compare inclusion probabilities, selections at the 0.5 threshold and predictive distributions. |
| 8 and 17 · Figure 4 | When the model predicts 70%, are about 70% of those variables active? | 10,000 held-out simulations. Divide probabilities into ten equal-count bins and measure the weighted mean absolute gap (ECE), maximum gap and subgroup calibration. |
| 9 | How does prediction compare with TabPFN? | Reuse the 144 main settings. Compare errors on new rows using 64 subset draws, the 0.5 threshold and the true variables. Paired comparisons require identical test data for both methods. |
| 10 · Figure 5 | Does knockoff+ meet its 10% and 20% false discovery rate targets? | 4,800 datasets with two knockoff constructions each, using known and estimated covariance. Measure false discovery rate and power. Use 20 column swap checks to verify the implementation. |
| 11 | Do the conclusions depend on initialization? | Compare three independent runs of the standard model on the same tests. A single seed at the paper’s scale cannot provide the across-seed standard deviation. |
| 12 | Do the results hold for real predictors when the truth is known? | Simulate responses using the Superconductivity, US crime, Tecator and Topo 2.1 matrices. Seven source and sample size combinations × four designs × two noise levels × 25 repetitions give 1,400 datasets. |
| 13 | With observed responses, does the model select added variables that carry no useful information? | Add permuted columns to 350 splits of the same four sources. Measure their share of the selection and prediction error relative to TabPFN. The original variables with a causal effect are unknown. |
| 14 | Which simulations does the model learn from? | Reconstruct the data distribution, dependence structure, active effects and noise. This table specifies parameters. Distribution checks include 114,000 tasks. |
| 19 | How much does prediction error exceed irreducible noise? | On the 9,720 exact recovery datasets, compare errors relative to the noise standard deviation. Use model-averaged predictions, predictions given the true active variables and least squares on those same variables. |
| Appendix C · Figure 6 | How does the frequency of a rare structure affect its detection threshold? | Exact Bayesian calculation on a simplified example. The 35 settings × 60 repetitions give 2,100 datasets with 304 candidate structures and seven prior weights. This experiment runs independently of the network. |

The four main designs use a Friedman function with interactions (A), a nonlinear sum (B), effects that depend on other variables (C) and a fixed network (D). The 144 settings in Table 1 combine 4 designs, 2 sample sizes (100 and 300), 3 predictor counts (50, 200 and 500), 3 correlations (0, 0.5 and 0.8) and 2 signal-to-noise ratios (1 and 5). Linear designs with 5 and 10 relevant variables complete the exact recovery test.

The baselines include Lasso, Elastic Net, SCAD, MCP, BART, DART, GP-ARD, LassoNet and TabPFN. The paper’s TabPFN permutation importance comparison in Table 1 covers 1,440 datasets. I report the smaller trials with a single estimator separately. The [methodology](METHODOLOGY.md) describes the variants and implementation choices.

## An example of what reduced training can tell us

AUPRC measures how well the model ranks relevant variables. Higher scores indicate better rankings. For Table 1, I evaluated all my checkpoints below on the **same 7,200 reconstructed datasets**. The author’s private draws may differ.

| Weights evaluated | AUPRC | Interpretation |
|---|---:|---|
| Reduced standard, seed 0, 4,000 steps | 0.6123 | Reduced training schedule |
| Standard with original batch target, 48,067 steps | 0.7845 | Intermediate checkpoint |
| Same network, 51,039 steps | 0.7871 | Additional intermediate measurement |
| [Final standard with original batch target](output/verification/main-80000/README.md), 80,000 steps | 0.7975 | Training and all 7,200 tests complete |
| Published standard, Table 1 | 0.754 | Paper’s reference result on its own datasets |

The [breakdown by design](output/verification/panels/full_main_grid.csv) and [comparison of two checkpoints](output/verification/interim-51039/paired.csv) show that performance was still changing. I retained the planned final step even when an intermediate score was closer to the paper’s. The difference between the reduced standard model and the model trained with the original batch target combines the effects of batch size, schedule, training data and hardware.

**Scope of the result.** The [paper and its typesetting sources](https://arxiv.org/abs/2610.21950) are public. The exact deterministic identifier for each simulation and the fixed weights for design D are unavailable. I used seed 0 for D and 256 synthetic test rows when the test size was unspecified. Following the schedule and reproducing my own files byte for byte cannot guarantee agreement with the published results.
