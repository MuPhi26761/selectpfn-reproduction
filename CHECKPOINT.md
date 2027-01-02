# SelectPFN · Verified progress

**Only `main-0` with seed 0 followed the standard schedule of 80,000 updates with a target of 350,000 cells per batch.** Training resumed on an L4 at step 53,331. The reduced runs and evaluations on the Mac used no Colab compute units.

The [experiment guide](EXPERIENCES.md) maps the 20 tables to the model variants. The [standard model inventory](output/verification/standard_scope.csv) lists 230 metrics across 16 tables. The available baselines support 205 of these once the corresponding tests are complete. In this snapshot, **205 metrics** have complete results at the paper’s scale. Of these, **34 match at the published precision**, including uncertainty estimates.

## Verified status

The [CPU replay](output/verification/tested_replay_notebook.json) of the [measurement archive](output/verification/record_manifest.json) `ca1a8ae7cd7f` rebuilt 7 reports and 42 figures from 750 verified files. The model checkpoints and budget readings have separate timestamps. Live counters may have advanced since this snapshot.

| Series | Recorded | Coverage and remaining work |
|---|---:|---|
| Standard model, target of 350,000 cells per batch | 80,000 / 80,000 | Training complete. Model weights and optimizer state verified. |
| Standard model evaluations at 80,000 steps in this archive | 9 / 9 | 50,990 of 50,990 evaluations, including the initial subsets |
| Table 6, variants with 40,000 steps and a target of 16,000 cells per batch | 7 / 9 | 9 started, 348,630 updates verified, 2 evaluated on 3,000 cases each in this archive |
| Reduced models | 17 / 17 | All reduced training runs complete |
| Reduced training updates | 52,000 / 52,000 | 0 remaining |
| Reduced model evaluations | 44 / 44 | 28,936 of 28,936 cases measured |
| Baseline comparisons under the reduced protocol | 42 / 42 | 18,906 of 18,906 cases measured |
| Reduced models evaluated at the paper’s test counts | 42 / 44 | 209,840 cases counting each model separately |
| Gaussian process model, target of 16,000 cells per batch | 93,584 / 100,000 | The paper reports evaluations at 25,000 and 100,000 steps. The latter is the final checkpoint. |

A completed reduced run has reached its scheduled number of training steps. Test evaluations and comparisons with the paper have separate counts. The extended tests include the initial cases, so the rows overlap. The [results report](output/BILAN.md) details the schedules and outcomes.

The [latest verified export](output/verification/colab-main-0-paper-80000.json) contains the weights and optimizer state after 10,320,375 tasks and 27,999,116,703 cells. The [continuity check](output/verification/segments/main-78870-80000.json) covers the final 1,130 L4 updates, or 111,500 tasks in 1,119 seconds. The [throughput measurements](output/verification/a100/production.csv) and [optimization trials](output/verification/a100/index.html) distinguish training from speed tests.

As of 2026-12-29 at 07:05 UTC, timed connections accounted for 99.14 compute units. The [budget log](output/verification/a100/allowance.json) also takes the change in the balance into account, bringing recorded usage to 99.77 of the 150 authorized units. After setting aside 8 units, **42.23 units** remained available. No Colab session was active at the last reading.

## Available results

- The [50,990 evaluations](output/verification/standard_overlap.csv) cover 19,490 distinct datasets and 10,000 calibration tasks with separate identifiers. Prediction used 12,950 distinct test sets. Tables 9 and 19 share 4,320 of them.
- In [Tables 8 and 17](output/verification/panels/final_calibration_strata.csv), 10 of 10 observable groups fell within the 0.05 tolerance, as in the paper. Expected calibration error was 0.000673 versus 0.0005 in the paper, and AUPRC was 0.6869 versus 0.691. The 10,000 simulations produced 1,083,752 probabilities, compared with 1,060,307 in [Figure 4](output/verification/panels/final_reliability.csv).
- [Table 13](output/verification/openml-80000/README.md) · At 80,000 steps, the ratio of SelectPFN’s RMSE to TabPFN’s on observed responses was **1.2270** over 350 splits. The paper reports 1.325.
- [Table 12](output/verification/openml-80000/README.md) · At 80,000 steps, AUPRC on OpenML predictors with simulated responses was **0.5658** over 1,400 datasets. The paper reports 0.517.
- [Table 6](output/verification/sweep-80000/README.md) · At 80,000 steps, AUPRC on the pure interaction test was **0.9202** over 3,000 datasets. The paper reports 0.905.
- [Table 3](output/verification/low-80000/README.md) · With 20 predictors, AUPRC at 80,000 steps was **0.9329** over 2,400 datasets. The paper reports 0.916.
- At **80,000 steps**, the [standard model](output/report/index.html) reached **0.7975** AUPRC on 7,200 test datasets. The paper reports 0.754.
- In [Table 7](output/gp-compact/index.html), the small-batch network at 25,000 steps had a mean absolute error of 0.1502 and matched the reference selection on 1,177 of 2,000 tasks. Agreement was **58.85%** versus **78.00%** in the paper at the same step.
- The archived [Table 6 report](output/omega-compact/index.html) compares 2 variants at 40,000 steps on the same 3,000 cases as the models trained for 2,000 steps.
- In [Table 9](output/verification/panels/table9_estimates.csv), the model at 80,000 steps achieved an RMSE ratio of **0.9509** relative to TabPFN with eight estimators. The comparison covers 15 repetitions of each of the 144 settings. The paper reports 0.946 over 50 repetitions.
- In [Table 20](output/verification/low-80000/table20.csv), the AUPRC advantage over LinearPFN rounds to +0.050 in both studies. The lower endpoints of the 95% intervals differ by 0.001.
- On the 72 design D simulations from the first two repetitions, the standard model scored 0.8071 AUPRC with my original response generator and averaged 0.7017 over [64 alternative draws](output/verification/panels/design_D_paired.csv). The author’s generator weights are unknown. Table 1 retains the original 7,200 simulations.
- On the [7,200 simulations in Table 9](output/report/comparison.csv), selecting at the 50% threshold gave an RMSE ratio of 1.0887 relative to the same network given the active variables. The paper reports 1.087. The corresponding CRPS ratio was 1.2386 versus 1.228. Both comparisons are independent of TabPFN.
- On the [9,720 cases in Tables 4 and 18](output/verification/panels/standard_support.csv), the standard model recovered the exact set of relevant variables 4,177 times at 80,000 steps and 658 times at 4,000 steps. On the 540 design C datasets with 800 rows, it recovered the exact set 167 times, a rate of 0.3093 versus 0.244 in Table 11.
- In the [design D check](output/verification/panels/design_D_recovery.csv), the exact recovery rate varied with the response generator. On the same 36 datasets with 300 rows, the original draw produced 11 successes, or 0.3056, versus a mean of 0.0551 over 64 alternative draws. The main result retains the original draw and all 540 datasets.
- The same check covers 36 datasets with 800 rows. The original draw produced 24 successes, or 0.6667, compared with a mean of 0.2639 over the 64 alternative draws.
- On the same 9,720 datasets in [Table 19](output/verification/panels/support_prediction_training.csv), the ratio of prediction errors at 80,000 and 4,000 steps was 0.7770. When both models received the true active variables, the ratio was 0.8016.
- The [comparison with the paper](output/compare/index.html) separates the results at the paper’s scale from those under the reduced protocol. The three reduced standard models averaged 0.6192 AUPRC over the 7,200 variable selection tests.
- The four checkpoints at 7,698, 21,543, 36,662 and 48,067 steps each have nine evaluations covering 4,998 cases. On 720 common cases, AUPRC rose from 0.7120 to 0.7333, 0.7754 and 0.7809. On the same 7,200 cases across checkpoints, the scores were 0.7149, 0.7394, 0.7805 and 0.7845, respectively.
- An [additional check](output/verification/interim-51039/paired.csv) on 7,200 cases gave 0.787086 AUPRC at 51,039 steps versus 0.784454 at 48,067. This check leaves the five points on the learning curve unchanged. The final model’s tests at 80,000 steps have a separate count.
- The TabPFN permutation test covers 144 cases with one estimator. The paper uses eight estimators over 1,440 cases. The [eight-estimator check](output/verification/panels/permutation_ensemble.csv) reuses 48 of those datasets with 50 predictors. The separate prediction comparison uses identical training and test data for each pair of models.
- In [Table 19](output/verification/panels/support_prediction_pairs.csv), ordinary least squares receives the true active variables. Recomputing all 9,720 reference errors gave identical results. The ratio of the standard model’s prediction error to this reference was 1.1491 over 9,720 cases at 4,000 steps and 0.8928 over the same 9,720 cases at 80,000 steps.

The independent results differ from those in the paper. The public materials do not fully specify the simulation hash or the fixed weights for design D. The rendering of all 59 pages was verified separately.

## Work in progress and next steps at this checkpoint

1. Keep the 80,000-step archives and complete log to verify continuity. All nine standard model evaluations cover the paper’s test counts. The small-batch branch that started at step 48,067 remains separate.
2. All nine interaction weight variants reached 2,000 steps and 3,000 test cases each. The knockoff model reached 3,000 steps and passed the 20 swap checks and the initial test on 960 cases. All nine initial evaluations of the large network were verified.
3. Check the extended exact recovery and false discovery control results. The largest paired comparison with TabPFN covers 2,160 of 7,200 cases. Verify additional repetitions while keeping the initial cases unchanged.
4. Compare the checkpoints at 25,000 and 100,000 steps on the same 2,000 tasks.
5. For [Table 6](EXPERIENCES.md#table-6--effect-of-interaction-frequency), the [latest verified checkpoints](output/verification/verified_models.csv) give the step count for each mixture weight. For seed 0, the counts were 40,000 steps (0%), 40,000 (1%), 29,538 (3%), 39,092 (12%) and 40,000 (30%). For seed 1, they were 40,000 steps (1%), 40,000 (3%), 40,000 (12%) and 40,000 (30%). Results on the 3,000 test datasets are reported after 40,000 steps and prediction checks.

The [CPU replay](README.md) requires the notebook and measurements from the same release. The latest weights, AdamW state, session notebook and detailed account records remain in a private local backup.
