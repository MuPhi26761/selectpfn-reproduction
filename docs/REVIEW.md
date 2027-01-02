# SelectPFN · Presentation choices and verification of the initial suggestions

The [README](../README.md) opens with the question behind my internship project. What can the prototype already do, and which conclusions require more computation? The [source table](NUMBERS.md) lists the files, line numbers, columns and calculations behind each reported result.

## Outdated claims and points that needed clarification

| Initial suggestion | What I verified |
|---|---|
| Two evaluations at 40,000 steps for Table 6 | **Outdated for the repository as a whole.** This was accurate for the [archive](../CHECKPOINT.md#verified-status). I later recorded an [additional evaluation at 1%](../analysis/gaps/README.md#recompute-from-the-public-repository). [Lines 33, 64 and 95](../analysis/gaps/interactions.csv) each cover 3,000 tests. Seven of the nine training runs reached the target. |
| The GP model is still training toward 100,000 steps | The [latest public record](../output/verification/verified_models.csv#L26) shows 93,584 steps. I could not determine whether the run was still active. The 100,000-step test has not been run. In the 100,000-step GP row, the `expanded` column uses a 5,000-step approximation. |
| Partial coverage of the TabPFN permutation test | **Correct, with two distinct protocols.** [Line 200 of the consolidated file](../output/compare/results.csv#L200) contains one case. Separate checks cover [144 cases with one estimator](../output/verification/panels/importance_pairs.csv#L7), including [48 with eight estimators](../output/verification/panels/permutation_ensemble.csv#L2). All 48 use 50 predictors. The paper’s target is 1,440. The counts overlap. |
| Agreement on A–C for all four suggested methods | **Relative agreement only.** On C, Lasso scores 0.230 in the paper and 0.189 here over 1,800 cases. For each of the four methods, the differences on A–C are smaller than on D. [Table 16](../output/compare/results.csv#L1059-L1142) |
| A–C reference of about 0.779 | Correct as an estimate from the points in the published figure. The [range consistent with rounding](../output/verification/panels/main_designs.csv#L27) is 0.776 to 0.780. The paper does not print this mean. The range describes rounding uncertainty alone. |
| Knockoff+ power of 0.25 | Correct to two decimal places. To three decimal places, 0.25296875 rounds to **0.253**. This result uses exact knockoffs, 20 active variables and a target of 0.200. [Line 667](../output/compare/results.csv#L667) |
| Calibration error of 0.0007 and detection threshold of 197.6 | Both are valid rounded values. The [raw calibration error](../output/compare/results.csv#L592) is about 0.000673 and the [threshold](../output/compare/results.csv#L525) is 197.605 to three decimal places. I report the former in thousandths. |
| One twentieth of the steps and 16,000 cells unless otherwise stated | Correct for all 17 variants in the [main reduced training plan](../EXPERIENCES.md#L64). I excluded the separate preliminary runs with [4,096 cells](REPRODUCTION_LOG.md#L222) from the README. The later runs at 40,000 and 25,000 steps match the reference step count for a variant or a checkpoint and use smaller batches. [Schedules](../METHODOLOGY.md#resource-limited-replication) |
| Meaning of the consolidated file’s columns | `original` includes comparison methods, some with incomplete coverage. `expanded` denotes a larger test grid. It also includes some comparisons at the paper’s scale. I checked the test counts against the [steps reached](../output/extended/jobs.csv) and the [evaluation summary](../CHECKPOINT.md). |

The other numerical references agree at their original precision. Differences due to rounding represent the same measurements.

## Figures

| Suggestion | Decision | Rationale |
|---|---|---|
| 1 · AUPRC by design for four methods | Kept | Now Figure 3. It shows that the comparison methods also score higher on D. |
| 2 · Paired gains in Tables 15 and 20 | Kept | I added the prototype to all 15 comparisons. The gain over LinearPFN changes sign between scales. |
| 3 · Exact recovery for six designs and three sample sizes | Replaced | Figure 1 compares the paper, the standard model and the prototype on the same metrics. This addresses the internship question directly. All [18 combinations](../output/compare/results.csv#L1221-L1328) remain available. |
| 4 · Progress at five checkpoints, with and without D | Replaced | Figure 5 compares the prototype with TabPFN on simulated and observed responses. The [checkpoints](../output/verification/panels/main_designs.csv) describe a single run. I report the result without D in the text. |
| 5 · Information curve and two interaction frequencies | Replaced | Figure 4 keeps the endpoints, adds the 1% measurement and compares the two settings directly. The standard model has its own training mixture. |
| 6 · Sensitivity to 64 alternative generator networks | Kept | This figure tests the explanation in Section 4.1 with the fitted model held fixed. It distinguishes the 72 cases in the check from the 1,800 published cases for D. |

## Experiments and scale

Scale describes the protocol I used. The test count gives coverage separately. Table numbers refer to the paper.

| Suggestion | Decision | Scale and rationale |
|---|---|---|
| Standard model, seed 0, runtime and hardware | Kept | Full. The [log](../output/verification/colab-main-0-paper-80000.json) confirms 80,000 steps, a target of 350,000 cells, 10,320,375 tasks and about 17.6 hours on an A100, a T4 and then an L4. The [published runtime](REPRODUCTION_LOG.md#L217) is for an RTX 4090. |
| Tables 1, 15 and 16 · selection | Kept | Full for the 7,200 tests and 12 paired comparisons. Reduced for the prototype evaluated on the same cases. |
| TabPFN permutation | Replaced | Separate rows distinguish eight estimators on 48 cases (Full) from one estimator on 144 cases (Reduced). |
| Tables 3 and 20 · 20 predictors | Kept | Full for 2,400 tests and all three paired comparisons with complete coverage in Table 20. |
| TabPFN SHAP | Kept | Full for the method with eight estimators. Coverage remains 48 of 960. |
| Tables 4, 18 and 19 | Kept | Full. I report selection and prediction separately for the same 9,720 cases. |
| Table 6 · standard model | Kept | Full. Each of the 30 conditions has 100 tests. |
| Tables 8 and 17 | Kept | Full. The ten observable strata and the pooled probabilities come from 10,000 tasks. |
| Table 9 | Kept | Full for the standard model. The comparison with TabPFN covers 2,160 of the 7,200 datasets. |
| Table 12 | Kept | Full. Simulating the response makes the active variables known for 1,400 datasets. |
| Table 13 | Kept | Full. The 350 splits measure prediction on observed responses. |
| SelectPFN-L at 6,000 steps | Kept | Reduced. A 6,000-step run cannot establish what would happen after the paper’s 120,000 steps. |
| Seeds 1 and 2 at 4,000 steps | Kept | Reduced. I compare them with seed 0 at the same step count. |
| Table 5 · removing interaction-only cases | Replaced | Reduced at 4,000 steps. The [ablation](../METHODOLOGY.md#prior-and-training) also changes weak effects and main effects. |
| Table 10 · knockoff+ at 3,000 steps | Kept | Reduced. Two constructions use the same 4,800 datasets. The main result covers the 1,600 cases with large supports and exact knockoffs. |
| Table 6 · nine networks at 2,000 steps | Kept | Reduced. They cover all nine combinations of weight and seed in the paper. |
| Table 6 · nine variants targeting 40,000 steps | Replaced | Reduced. Seven training runs finished and I verified three evaluations, including one recorded after the archive. |
| Table 7 · step 25,000 | Kept | Reduced for small-batch training. The Bayesian reference uses exact enumeration. |
| Table 7 · step 100,000 | Replaced | Not run for the final test. The latest public step count falls short of the target. |

I added the full Holm corrections (Not run, only bounds are available), the short GP runs and the column-swap check (Reduced), the references for Tables 7 and 10, the generator check and the Bayesian example (Full for the size of these tests). The example uses a [reconstructed grid](../METHODOLOGY.md#exact-posterior-and-prior-weight-studies). The [source lines](NUMBERS.md#interpretation-training-and-tests) document each classification.

## Numerical references

Values below appear in the order paper, then reproduction. Line numbers refer to [results.csv](../output/compare/results.csv). [NUMBERS.md](NUMBERS.md) lists the columns and test counts.

| Reference | Decision | Rationale |
|---|---|---|
| Table 1 · AUPRC, 0.754 and 0.797 | Kept | Line 3. The prototype scores 0.612 on the same test. |
| Table 1 · false discovery proportion, 0.070 and 0.072 | Kept | Line 12, Figure 1. Recall helps interpret this proportion. |
| Table 1 · exact recovery, 0.192 and 0.245 | Kept | Line 15. The difference from the prototype’s 0.008 is particularly clear. |
| Table 3 · AUPRC, 0.916 and 0.933 | Kept | Line 291. This covers the case with 20 predictors. |
| Table 20 · gain over LinearPFN, +0.050 and +0.050 | Kept | Line 1420. The prototype gives −0.050. |
| Table 6 · detection, 0.970 and 0.955 | Kept | Line 529, Figure 4. I counted 191 individual detections out of 200 across 100 datasets. |
| Table 6 · 50% threshold, 249.000 and 197.605 | Omitted | Line 525. The threshold requires fitting a curve to the information index. Observed detection addresses the question more directly. |
| Table 8 · mean calibration error | Replaced | Line 592. Reporting the errors in thousandths, 0.500 and 0.673, distinguishes two values that would otherwise round to the same number. |
| Table 8 · ten strata within a tolerance of 0.050 | Kept | Line 595. This is the simplest calibration check to interpret. |
| Table 9 · ratio to TabPFN, 0.946 and 0.951 | Kept | Line 602. The 2,160 available pairs show the direction of the comparison. |
| Table 9 · threshold selection versus known active variables, 1.087 and 1.089 | Omitted | Line 608. This reference compares two versions of the same predictor and addresses a different question. |
| Table 12 · AUPRC, 0.517 and 0.566 | Kept | Line 730. The active variables are known even though the inputs are real. |
| Table 13 · ratio to TabPFN, 1.325 and 1.227 | Kept | Line 831. The direction of the comparison differs from the simulated test. |
| Table 6 · ω from 0 to 0.300, 800 rows and SNR 5 | Kept | Lines 452 and 501. For seed 0, detection rises from 0.010 to 0.890 in the paper and from 0.005 to 0.100 here. |
| Table 7 · error, 0.047 and 0.150 | Kept | Line 546. It compares individual probabilities with the exact calculation. |
| Table 10 · power, 0.640 and 0.253 | Kept | Line 667. The ranking relative to Lasso changes. |

## Which discrepancies I discussed

I ranked discrepancies by how they affect the interpretation of the prototype. Differences in AUPRC and power measure different outcomes.

| Suggestion | Decision | Rationale |
|---|---|---|
| Weights of the network generating D | Kept | I discuss this first. It affects the overall mean and can be tested with SelectPFN held fixed. The author’s draw remains unknown. |
| Residual gap on A–C | Replaced | I describe it in one sentence below Figure 3. The gap persists, but none of the checks identifies its cause. |
| Reimplemented comparison methods | Kept | Group-MCP lets me compare two tuning choices on the same 48 datasets. |
| Experiments at reduced scale | Replaced | I discuss interaction detection, knockoff+ power and Bayesian probabilities separately. Each calls for different explanations and checks. |
| Unspecified details | Omitted | A general list would not establish a cause. I discuss the weights for D and the Group-MCP settings where they affect the results. The [methodology](../METHODOLOGY.md) covers the other assumptions. |

### Other discrepancies left out of the README

- **Selection by sample size** · The result for D at 800 rows, 0.230 versus 0.617 on 540 datasets, overlaps with the more direct generator check. [Table 18](../output/compare/results.csv#L1287)
- **Network size and seeds** · The corresponding variants did not receive the paper’s full training schedule. For SelectPFN-L, duration and architecture change together. [Comparison](../EXPERIENCES.md#tables-1-to-3-and-15--how-much-does-the-large-network-gain)
- **Table 5 ablation** · Several components of the mixture change together. The Table 6 sweep makes the role of interactions easier to interpret. [Details](../METHODOLOGY.md#table-6-training-plan)
- **Calibration task mixture** · The [reweighting checks](../analysis/gaps/calibration.csv) are exploratory. The original value remains the primary estimate.
- **Other methods, settings and significance tests** · The GP-ARD, DART and Bayesian network checks and the [Holm bounds](../output/verification/holm-80000/README.md) provide technical detail. Group-MCP alone illustrates sensitivity to implementation choices.
- **Prediction and real data** · The concentration of error on [Tecator](../analysis/gaps/real_prediction.csv#L15) describes my result. It cannot explain how much of the difference between the studies comes from this dataset. [Table 19](../output/compare/results.csv#L1329-L1418) documents the relationship with noise and known active variables.
- **Numerical precision, curve integration, runtime and the simplified Bayesian experiment** · The [numerical checks](../analysis/gaps/integration.csv) and [implementation choices](../METHODOLOGY.md) have a narrower scope. The hardware differs and I reconstructed some simulation parameters.

## Suggested sources

| Source | Decision | Rationale |
|---|---|---|
| [results.csv](../output/compare/results.csv) | Kept | Main comparison. I checked the value and count columns together. |
| [main_designs.csv](../output/verification/panels/main_designs.csv) | Kept | Estimate for A–C from the published points and the final score. |
| [main_intervals.csv](../output/verification/panels/main_intervals.csv) | Omitted | Intervals for individual means do not cover new generator draws. Paired intervals are more informative here. |
| [standard_pairs.csv](../output/verification/panels/standard_pairs.csv) | Kept | Independent check of the effect estimates and interval bounds in Figure 2. |
| [standard_support.csv](../output/verification/panels/standard_support.csv) | Kept | Counts for exact recovery. The file retains the breakdown by sample size. |
| [standard_sweep.csv](../output/verification/panels/standard_sweep.csv) | Kept | Check of the denominators and both interaction variables. |
| [table9_estimates.csv](../output/verification/panels/table9_estimates.csv) | Kept | Both models use the same number of repetitions and pairs in the comparisons with TabPFN. |
| [final_reliability.csv](../output/verification/panels/final_reliability.csv) | Replaced | The [observable strata](../output/verification/panels/final_calibration_strata.csv) test the tolerance. The fixed-width bins in the published figure address a different question. |
| [design_D_by_weight.csv](../output/verification/panels/design_D_by_weight.csv) | Kept | One point per draw, with seed 0 shown separately. |
| [design_D_sensitivity.csv](../output/verification/panels/design_D_sensitivity.csv) | Kept | Check of the number of draws, the mean and the rank of the original draw. |
| [design_D_recovery.csv](../output/verification/panels/design_D_recovery.csv) | Omitted | The primary check concerns AUPRC. This file covers exact recovery. |
| [omega_conditions.csv](../output/omega-compact/omega_conditions.csv) | Kept | Check of both endpoints at a fixed seed. |
| [omega_pooled.csv](../output/omega-compact/omega_pooled.csv) | Replaced | The [results by condition](../analysis/gaps/interactions.csv) separate sample size and noise and include the later measurement at 1%. |
| [Standard model log](../output/verification/colab-main-0-paper-80000.json) | Kept | Runtime comes from the elapsed seconds counter and hardware from the session history. |
| [targets.csv](../reference/targets.csv) | Kept | Check of all 1,465 published entries and their identifiers. |
| [CHECKPOINT.md](../CHECKPOINT.md) | Kept | Dated training record, supplemented by the [step counts](../output/verification/verified_models.csv) and the result recorded after the archive. |
| [Sources and unresolved details](../METHODOLOGY.md#sources-and-unresolved-details) | Kept | This section dates the review of public sources. The sections on paired datasets and tuning explain the relevant assumptions. |

[Sources for each number](NUMBERS.md) · [Back to the README](../README.md)
