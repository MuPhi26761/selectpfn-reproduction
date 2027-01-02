# Numerical sources for the SelectPFN README

Line numbers start at 1 and include CSV headers. Read the raw file when a spreadsheet viewer hides them. The README and this key use the same local snapshot. Table numbers refer to the paper. Figure numbers below refer to the README.

I checked the first 1,465 data rows of [results.csv](../output/compare/results.csv) against [targets.csv](../reference/targets.csv). Each table, row, metric, statistic and published value agrees on the same physical line. A paper estimate with fewer printed decimals is padded for comparison. I round the stored estimates directly, without rounding an intermediate display.

## Key results

Each source number identifies the same line in both CSV files. The paper value comes from `published`. The prefix in the last column selects the three repository fields for the value, available test count and expected test count. A single count means that the two counts agree. I distinguish datasets from decisions and repeated uses of the same tests below.

| README line | Paper table · quantity | Paper | This repo | Test cases | File · line | Repository columns |
|---|---|---|---|---|---|---|
| 14 | 1 · main-0 / auprc | 0.754 | 0.612 | 7,200 | [results.csv · 3](../output/compare/results.csv#L3) | expanded_value, expanded_n, expanded_expected |
| 15 | 1 · main-0 / auprc | 0.754 | 0.797 | 7,200 | [results.csv · 3](../output/compare/results.csv#L3) | original_value, original_n, original_expected |
| 16 | 1 · main-0 / exact | 0.192 | 0.008 | 7,200 | [results.csv · 15](../output/compare/results.csv#L15) | expanded_value, expanded_n, expanded_expected |
| 17 | 1 · main-0 / exact | 0.192 | 0.245 | 7,200 | [results.csv · 15](../output/compare/results.csv#L15) | original_value, original_n, original_expected |
| 18 | 3 · main-0 / auprc | 0.916 | 0.933 | 2,400 | [results.csv · 291](../output/compare/results.csv#L291) | original_value, original_n, original_expected |
| 19 | 7 · gp-25k / mae | 0.047 | 0.150 | 2,000 | [results.csv · 546](../output/compare/results.csv#L546) | compact_gp_value, compact_gp_n, compact_gp_expected |
| 20 | 8 · main-0 / ece × 1,000 | 0.500 | 0.673 | 10,000 | [results.csv · 592](../output/compare/results.csv#L592) | original_value, original_n, original_expected |
| 21 | 9 · main-0 / bma_tab | 0.946 | 0.951 | 2,160 of 7,200 | [results.csv · 602](../output/compare/results.csv#L602) | original_value, original_n, original_expected |
| 22 | 10 · big-exact-knockoff / power_20 | 0.640 | 0.253 | 1,600 | [results.csv · 667](../output/compare/results.csv#L667) | expanded_value, expanded_n, expanded_expected |
| 23 | 12 · main-0 / auprc | 0.517 | 0.566 | 1,400 | [results.csv · 730](../output/compare/results.csv#L730) | original_value, original_n, original_expected |
| 24 | 13 · main-0 / tab_ratio | 1.325 | 1.227 | 350 | [results.csv · 831](../output/compare/results.csv#L831) | original_value, original_n, original_expected |

Expected calibration error is in thousandths to keep three decimals without hiding the difference. The paper gives 0.0005. The recorded value is 0.0006729697196883628. Multiplication by 1,000 is a change of units. For the other rows, reported decimals are on their original scale.

## Interpretation, training and tests

Numbers in prose, headers and image descriptions are indexed here. Section numbers, local figure numbers and axis ticks are navigation or display choices. A link to a text file names the relevant sentence or table column in the last column below.

| README lines | Number or claim | File · line | Column or calculation |
|---|---|---|---|
| 1–5 | arXiv 2610.21950, one standard run | [REPRODUCTION_LOG.md · 1](REPRODUCTION_LOG.md#L1) · [CHECKPOINT.md · 3](../CHECKPOINT.md#L3) | Paper identifier, sole standard schedule |
| 3–5, 9–10 | Inclusion, prediction and shared test draws | [EXPERIENCES.md · 36](../EXPERIENCES.md#L36) · [METHODOLOGY.md · 35](../METHODOLOGY.md#L35) · [README.md · 35](../analysis/gaps/README.md#L35) | Selection rule, test seeds, matching procedure |
| 5, 42, 81 | 12 main baselines at both scales | [standard_pairs.csv · 2-13](../output/verification/panels/standard_pairs.csv#L2-L13) · [results.csv · 898-966](../output/compare/results.csv#L898-L966) | 12 unique reference values, cases = 7,200. The 12 delta rows in Figure 2 have positive original_value and expanded_value. |
| 26 | Direction of the two prediction comparisons | [results.csv · 602-604](../output/compare/results.csv#L602-L604) · [results.csv · 831-833](../output/compare/results.csv#L831-L833) | published and original_value compared with 1. See Figure 5 for intervals and paired counts. |
| 27 | About three quarters of the main gap | [localization.csv · 7](../analysis/gaps/localization.csv#L7) · [main_designs.csv · 26-31](../output/verification/panels/main_designs.csv#L26-L31) | D share_lo = 0.710663 and share_hi = 0.776361. The weighted D gap divided by the overall gap gives a range due to paper rounding, not a confidence interval. |
| 28 | Seed and comparator limits | [CHECKPOINT.md · 3-5](../CHECKPOINT.md#L3-L5) · [EXPERIENCES.md · 111-112](../EXPERIENCES.md#L111-L112) | Only seed 0 ran at the paper’s scale. Available and intended counts differ. |
| 34 | Strictly above 0.500 | [EXPERIENCES.md · 36](../EXPERIENCES.md#L36) | Selection rule |
| 34 | 60 and 1,762 on 7,200 tests | [integration.csv · 20](../analysis/gaps/integration.csv#L20) · [integration.csv · 2](../analysis/gaps/integration.csv#L2) | exact_cases and cases, prototype and main, designs = ABCD |
| 36 | Recall 0.612 / 0.670 / 0.347 | [results.csv · 9](../output/compare/results.csv#L9) | published, original_value, expanded_value. Both counts are 7,200. |
| 38–42 | 20 predictors, 2,400 pairs, +0.050 / +0.050 / −0.050 | [results.csv · 1420](../output/compare/results.csv#L1420) · [standard_pairs.csv · 14](../output/verification/panels/standard_pairs.csv#L14) · [EXPERIENCES.md · 289](../EXPERIENCES.md#L289) | delta estimates, cases, number of predictors |
| 46–49 | A–C, 5,400 cases, ≈0.779 / 0.793 | [main_designs.csv · 27](../output/verification/panels/main_designs.csv#L27) · [METHODOLOGY.md · 444](../METHODOLOGY.md#L444) | cases, figure_mean from paper markers and measured. The paper rounding envelope is paper_min to paper_max. This comparison omits D in both studies. |
| 53–56 | Two endpoint weights, later 1% evaluation, twice the steps | [verified_models.csv · 2](../output/verification/verified_models.csv#L2) · [verified_models.csv · 27-35](../output/verification/verified_models.csv#L27-L35) · [interactions.csv · 64](../analysis/gaps/interactions.csv#L64) | step or steps, model and cases. Full and Reduced mixtures also differ. |
| 60 | RMSE ratio of 1 | [BILAN.md · 27](../output/BILAN.md#L27) | SelectPFN divided by TabPFN. Equality of positive errors gives unity. |
| 73 | Paper range 300,000–400,000, 80,000 steps | [EXPERIENCES.md · 56-64](../EXPERIENCES.md#L56-L64) | Standard row and paragraph on reference schedule |
| 73 | Seed 0, target 350,000, 80,000 steps, 10,320,375 tasks | [colab-main-0-paper-80000.json · 8-9](../output/verification/colab-main-0-paper-80000.json#L8-L9) · [colab-main-0-paper-80000.json · 23](../output/verification/colab-main-0-paper-80000.json#L23) · [colab-main-0-paper-80000.json · 31-32](../output/verification/colab-main-0-paper-80000.json#L31-L32) | config.seed, config.cells, last.step, last.tasks |
| 74 | Paper 4.9 hours on RTX 4090 | [REPRODUCTION_LOG.md · 217](REPRODUCTION_LOG.md#L217) | Reported duration of the standard training run |
| 74 | This repo 17.6 GPU-hours on A100, T4 and L4 | [colab-main-0-paper-80000.json · 34](../output/verification/colab-main-0-paper-80000.json#L34) · [colab-main-0-paper-80000.json · 42-258](../output/verification/colab-main-0-paper-80000.json#L42-L258) | last.seconds = 63,317.823526433 divided by 3,600, rounded to one decimal. history[].hardware in order. These durations use different hardware. |
| 75 | 16,000 input cells per batch | [EXPERIENCES.md · 64](../EXPERIENCES.md#L64) · [CHECKPOINT.md · 15-21](../CHECKPOINT.md#L15-L21) · [METHODOLOGY.md · 103](../METHODOLOGY.md#L103) | Target per update. A large individual task can exceed it. |
| 81–83 | Standard, seeds 0–2, large model. 4,000 vs 80,000 and 6,000 vs 120,000 steps | [EXPERIENCES.md · 56-57](../EXPERIENCES.md#L56-L57) · [verified_models.csv · 13-16](../output/verification/verified_models.csv#L13-L16) · [results.csv · 19](../output/compare/results.csv#L19) · [results.csv · 704-714](../output/compare/results.csv#L704-L714) | Model names, steps and test counts. See expanded_n per seed, using only the auprc rows. |
| 84 | 8 estimators, 48 of 1,440, 50 predictors | [permutation_ensemble.csv · 2](../output/verification/panels/permutation_ensemble.csv#L2) · [CHECKPOINT.md · 51](../CHECKPOINT.md#L51) · [results.csv · 969](../output/compare/results.csv#L969) | features, cases, ensemble definition, published count. This is a fixed subset of the next row. |
| 85 | 1 estimator, 144 of 1,440 | [importance_pairs.csv · 7](../output/verification/panels/importance_pairs.csv#L7) · [EXPERIENCES.md · 111](../EXPERIENCES.md#L111) | ensemble, cases, target. The exploratory grid is separate from the single comparator case in the consolidated ledger. |
| 86 | 20 predictors, 2,400 cases, 3 comparisons | [EXPERIENCES.md · 289](../EXPERIENCES.md#L289) · [standard_pairs.csv · 14-16](../output/verification/panels/standard_pairs.csv#L14-L16) | reference and cases, paper Table 20 |
| 87 | 8 estimators, 48 of 960 | [importance_pairs.csv · 17](../output/verification/panels/importance_pairs.csv#L17) · [results.csv · 1426](../output/compare/results.csv#L1426) | ensemble, cases, target and original_n / original_expected |
| 88 | Holm tests across Tables 2, 15, 20 | [README.md · 3-5](../output/verification/holm-80000/README.md#L3-L5) · [METHODOLOGY.md · 31](../METHODOLOGY.md#L31) | Bounds only. The complete adjusted family has no estimate. |
| 89, 105 | 6 designs, 9,720 tests for selection and for prediction | [standard_support.csv · 2](../output/verification/panels/standard_support.csv#L2) · [EXPERIENCES.md · 289-290](../EXPERIENCES.md#L289-L290) · [results.csv · 1329-1414](../output/compare/results.csv#L1329-L1414) | cases. Sum the 18 main-0_bma rows of Table 19, 540 per cell. Shared datasets are counted separately by question. |
| 90 | Ablation, 4,000 steps, 7,200 main tests | [verified_models.csv · 9](../output/verification/verified_models.csv#L9) · [results.csv · 441-447](../output/compare/results.csv#L441-L447) · [EXPERIENCES.md · 291](../EXPERIENCES.md#L291) | step, expanded_n. Several prior components change together. |
| 91 | 30 settings, 3,000 tests | [standard_sweep.csv · 2-61](../output/verification/panels/standard_sweep.csv#L2-L61) · [results.csv · 525](../output/compare/results.csv#L525) | Select pair = 34. Sum cases once per (n, snr). The second variable pair reuses those tests. |
| 92 | 9 shorter runs at 2,000, 7 of 9 trained at 40,000 | [verified_models.csv · 17-25](../output/verification/verified_models.csv#L17-L25) · [verified_models.csv · 27-35](../output/verification/verified_models.csv#L27-L35) · [results.csv · 454-510](../output/compare/results.csv#L454-L510) | step, steps, complete. Each short run’s auprc has expanded_n = 3,000. |
| 92, 108 | 3 runs evaluated at 40,000, 3,000 tests each, including ω = 0.010 | [interactions.csv · 33](../analysis/gaps/interactions.csv#L33) · [interactions.csv · 64](../analysis/gaps/interactions.csv#L64) · [interactions.csv · 95](../analysis/gaps/interactions.csv#L95) · [README.md · 16](../analysis/gaps/README.md#L16) | model, step, cases for pooled rows (n = snr = 0). Only 0 and 0.300 are in the comparison archive. |
| 93–95 | 25,000, 1,250, 5,000, 4,000 steps and 2,000 tasks each. 93,584 of 100,000 saved | [jobs.csv · 43-45](../output/extended/jobs.csv#L43-L45) · [results.csv · 546](../output/compare/results.csv#L546) · [results.csv · 559](../output/compare/results.csv#L559) · [results.csv · 572](../output/compare/results.csv#L572) · [verified_models.csv · 10-11](../output/verification/verified_models.csv#L10-L11) · [verified_models.csv · 26](../output/verification/verified_models.csv#L26) · [CHECKPOINT.md · 38](../CHECKPOINT.md#L38) | compact_gp_n for the first, observed_step and records for the shorter schedules. The long run’s step is below steps. Its final evaluation is distinct from the 5,000-step proxy. |
| 96 | Posterior references, 2,000 tasks | [METHODOLOGY.md · 22](../METHODOLOGY.md#L22) · [jobs.csv · 85-87](../output/extended/jobs.csv#L85-L87) · [results.csv · 585-591](../output/compare/results.csv#L585-L591) | records and expected for gp, gpard and dart. The three numerical checks share the same simulated tasks. |
| 97 | 10 out of 10 at ±0.050 on 10,000 tasks | [results.csv · 595](../output/compare/results.csv#L595) · [EXPERIENCES.md · 208](../EXPERIENCES.md#L208) · [final_calibration_strata.csv · 2-11](../output/verification/panels/final_calibration_strata.csv#L2-L11) | published, original_value, original_n and tolerance. All ten within values are true. |
| 98 | 64 subsets, 7,200 predictions, 2,160 pairs | [EXPERIENCES.md · 295](../EXPERIENCES.md#L295) · [results.csv · 608](../output/compare/results.csv#L608) · [results.csv · 602](../output/compare/results.csv#L602) · [table9_estimates.csv · 17](../output/verification/panels/table9_estimates.csv#L17) | original_n, original_expected and cases. The matched subset spans 15 repetitions of all 144 settings. |
| 99 | 50,000–60,000 steps, 3,000 here. 4,800 tests per construction | [EXPERIENCES.md · 60](../EXPERIENCES.md#L60) · [verified_models.csv · 12](../output/verification/verified_models.csv#L12) · [results.csv · 626-689](../output/compare/results.csv#L626-L689) | step. Add count rows 626 and 668 for exact copies or 647 and 689 for estimated copies (3,200 + 1,600). |
| 100 | Lasso and random forest, 4,800 tests per construction | [jobs.csv · 82-83](../output/extended/jobs.csv#L82-L83) · [METHODOLOGY.md · 25](../METHODOLOGY.md#L25) · [results.csv · 626-702](../output/compare/results.csv#L626-L702) | Both methods have 9,600 records for the same 4,800 datasets with two knockoff constructions each. See original_n by support size. |
| 101 | 20 swap checks | [jobs.csv · 41](../output/extended/jobs.csv#L41) · [METHODOLOGY.md · 25](../METHODOLOGY.md#L25) · [results.csv · 1861-1862](../output/compare/results.csv#L1861-L1862) | records, expected and observed_step on the same knockoff model. The number of cases matches the design. The network used fewer steps. |
| 102–103 | 1,400 OpenML tests and 350 splits | [results.csv · 729](../output/compare/results.csv#L729) · [results.csv · 825](../output/compare/results.csv#L825) | count rows, published and original_value |
| 104 | 114,000 generator checks | [METHODOLOGY.md · 28](../METHODOLOGY.md#L28) · [EXPERIENCES.md · 300](../EXPERIENCES.md#L300) · [jobs.csv · 88](../output/extended/jobs.csv#L88) | Non-GP label audit. Table 14 defines the distribution. |
| 106 | 7 weights on 2,100 datasets | [METHODOLOGY.md · 29](../METHODOLOGY.md#L29) · [METHODOLOGY.md · 178](../METHODOLOGY.md#L178) · [EXPERIENCES.md · 302](../EXPERIENCES.md#L302) · [results.csv · 1768-1774](../output/compare/results.csv#L1768-L1774) | 35 settings × 60 repetitions. The same tasks are used at each weight. Intermediate grid points are reconstructed. |

## Evidence for the discrepancies

| README lines | Number or claim | File · line | Column or calculation |
|---|---|---|---|
| 114 | D · 0.680 / 0.810 on 1,800 cases | [results.csv · 1122](../output/compare/results.csv#L1122) | published, original_value, original_n |
| 115–119 | D · 72 cases, 0.807 / 0.702, 2 of 64 higher | [design_D_sensitivity.csv · 5](../output/verification/panels/design_D_sensitivity.csv#L5) · [design_D_by_weight.csv · 197-261](../output/verification/panels/design_D_by_weight.csv#L197-L261) · [METHODOLOGY.md · 37](../METHODOLOGY.md#L37) | cases, original, mean, higher, alternatives. The generator test is a subset, separate from the primary Table 16 result. |
| 123 | 0.300, 1,000 rows, signal-to-noise ratio 20. Detection 1.000 / 0.210 over 100 cases | [results.csv · 502](../output/compare/results.csv#L502) · [interactions.csv · 125](../analysis/gaps/interactions.csv#L125) · [omega_conditions.csv · 5](../output/omega-compact/omega_conditions.csv#L5) | published, compact_omega_value, compact_omega_n, omega, n, snr. Each case contributes two targets. |
| 124–125 | 158 misses, 130 in top six | [interactions.csv · 125](../analysis/gaps/interactions.csv#L125) · [README.md · 27](../analysis/gaps/README.md#L27) | targets − detected = 200 − 42. missed_inside counts guaranteed top-six ranks even when ties are broken adversely. |
| 125 | Training exposure at the same step count | [METHODOLOGY.md · 75-79](../METHODOLOGY.md#L75-L79) · [omega_plan.csv · 3](../output/verification/omega_plan.csv#L3) | tasks and paper_tasks refer to two training plans. Only the smaller-batch result is measured at this weight. |
| 22, 27, 130 | 20 active, 1,600 tests, 0.200 target. Power 0.640 / 0.253 | [results.csv · 667](../output/compare/results.csv#L667) · [data.py · 38](../selectpfn/data.py#L38) · [knockoffs.csv · 3](../analysis/gaps/knockoffs.csv#L3) | big-exact-knockoff, power_20, published, expanded_value, expanded_n. SIZES for L20 and B20. nominal is the target FDR. |
| 27, 131 | Lasso 0.470 / 0.477. 568 empty SelectPFN selections | [results.csv · 674](../output/compare/results.csv#L674) · [knockoffs.csv · 3](../analysis/gaps/knockoffs.csv#L3) | published and original_value for the same 1,600 tests. SelectPFN cases − discoveries_in = 1,600 − 1,032. |
| 137 | 0.047 / 0.150 on 2,000 tasks | [results.csv · 546](../output/compare/results.csv#L546) | published, compact_gp_value and compact_gp_n. Error averaged within each task first. |
| 138 | 823 disagreements, 515 omissions only | [gp_errors.csv · 2](../analysis/gaps/gp_errors.csv#L2) | tasks − correct_tasks = 2,000 − 1,177. omissions_only excludes mixed errors. The reference is the exact Bayesian decision. |
| 144 | 20 predictors, Group-MCP 0.766 / 0.520 on 2,400 cases | [results.csv · 383](../output/compare/results.csv#L383) · [EXPERIENCES.md · 289](../EXPERIENCES.md#L289) | published, original_value, original_n, low-dimensional panel |
| 145–146 | 48 cases, 0.517 and 0.412 | [neural_summary.csv · 2](../output/verification/panels/neural_summary.csv#L2) · [neural_summary.csv · 16](../output/verification/panels/neural_summary.csv#L16) · [METHODOLOGY.md · 153-159](../METHODOLOGY.md#L153-L159) | n and mean, study = low, metric = auprc, variants group and group_deep. Both settings are local sensitivity checks. |

## Figures

All plotted estimates are in the files below. The interactive display of a CSV on GitHub can number rows differently. For a raw line, use the physical line index in this document. The [plot script](../scripts/readme_figures.py) checks the source keys and label geometry.

### Figure 1 · Selection

Each line uses published, original_value, expanded_value, original_n and expanded_n from results.csv. The four metrics have different meanings. A lower false discovery proportion is better.

| Metric | Paper | Full | Reduced | Cases | File · line |
|---|---|---|---|---|---|
| auprc | 0.754 | 0.797 | 0.612 | 7,200 | [results.csv · 3](../output/compare/results.csv#L3) |
| tpr | 0.612 | 0.670 | 0.347 | 7,200 | [results.csv · 9](../output/compare/results.csv#L9) |
| fdp | 0.070 | 0.072 | 0.106 | 7,200 | [results.csv · 12](../output/compare/results.csv#L12) |
| exact | 0.192 | 0.245 | 0.008 | 7,200 | [results.csv · 15](../output/compare/results.csv#L15) |

### Figure 2 · Paired AUPRC differences

Each three-line range gives the estimate, lower and upper 95% endpoints in published, original_value and expanded_value. Counts use original_n and expanded_n. The panel file independently supplies the Full values in estimate, lo, hi and cases.

| Table · reference | Paper | Full | Reduced | Pairs | Comparison lines | Panel line |
|---|---|---|---|---|---|---|
| 15 · dart | 0.254 | 0.263 | 0.078 | 7,200 | [results.csv · 898-900](../output/compare/results.csv#L898-L900) | [standard_pairs.csv · 2](../output/verification/panels/standard_pairs.csv#L2) |
| 15 · bart | 0.216 | 0.230 | 0.045 | 7,200 | [results.csv · 904-906](../output/compare/results.csv#L904-L906) | [standard_pairs.csv · 3](../output/verification/panels/standard_pairs.csv#L3) |
| 15 · lasso | 0.242 | 0.258 | 0.072 | 7,200 | [results.csv · 910-912](../output/compare/results.csv#L910-L912) | [standard_pairs.csv · 4](../output/verification/panels/standard_pairs.csv#L4) |
| 15 · enet | 0.263 | 0.255 | 0.070 | 7,200 | [results.csv · 916-918](../output/compare/results.csv#L916-L918) | [standard_pairs.csv · 5](../output/verification/panels/standard_pairs.csv#L5) |
| 15 · scad | 0.240 | 0.263 | 0.078 | 7,200 | [results.csv · 922-924](../output/compare/results.csv#L922-L924) | [standard_pairs.csv · 6](../output/verification/panels/standard_pairs.csv#L6) |
| 15 · mcp | 0.244 | 0.286 | 0.101 | 7,200 | [results.csv · 928-930](../output/compare/results.csv#L928-L930) | [standard_pairs.csv · 7](../output/verification/panels/standard_pairs.csv#L7) |
| 15 · dc | 0.254 | 0.264 | 0.079 | 7,200 | [results.csv · 934-936](../output/compare/results.csv#L934-L936) | [standard_pairs.csv · 8](../output/verification/panels/standard_pairs.csv#L8) |
| 15 · hsic | 0.233 | 0.254 | 0.069 | 7,200 | [results.csv · 940-942](../output/compare/results.csv#L940-L942) | [standard_pairs.csv · 9](../output/verification/panels/standard_pairs.csv#L9) |
| 15 · gpard | 0.250 | 0.234 | 0.049 | 7,200 | [results.csv · 946-948](../output/compare/results.csv#L946-L948) | [standard_pairs.csv · 10](../output/verification/panels/standard_pairs.csv#L10) |
| 15 · group | 0.267 | 0.354 | 0.169 | 7,200 | [results.csv · 952-954](../output/compare/results.csv#L952-L954) | [standard_pairs.csv · 11](../output/verification/panels/standard_pairs.csv#L11) |
| 15 · lassonet | 0.211 | 0.287 | 0.101 | 7,200 | [results.csv · 958-960](../output/compare/results.csv#L958-L960) | [standard_pairs.csv · 12](../output/verification/panels/standard_pairs.csv#L12) |
| 15 · sparse | 0.395 | 0.492 | 0.307 | 7,200 | [results.csv · 964-966](../output/compare/results.csv#L964-L966) | [standard_pairs.csv · 13](../output/verification/panels/standard_pairs.csv#L13) |
| 20 · linear | 0.050 | 0.050 | -0.050 | 2,400 | [results.csv · 1420-1422](../output/compare/results.csv#L1420-L1422) | [standard_pairs.csv · 14](../output/verification/panels/standard_pairs.csv#L14) |
| 20 · dart | 0.173 | 0.177 | 0.077 | 2,400 | [results.csv · 1432-1434](../output/compare/results.csv#L1432-L1434) | [standard_pairs.csv · 15](../output/verification/panels/standard_pairs.csv#L15) |
| 20 · lasso | 0.197 | 0.218 | 0.117 | 2,400 | [results.csv · 1438-1440](../output/compare/results.csv#L1438-L1440) | [standard_pairs.csv · 16](../output/verification/panels/standard_pairs.csv#L16) |

### Figure 3 · Design scores

Table 16, columns published and original_value with original_n = 1,800 in each cell. Each pair below gives paper / this repo. I use the table’s printed precision here. The separate A–C estimate comes from the paper’s more finely positioned figure markers.

| Method | A | B | C | D | Source lines in results.csv, A through D |
|---|---|---|---|---|---|
| main-0 | 0.890 / 0.893 | 0.840 / 0.850 | 0.610 / 0.636 | 0.680 / 0.810 | 1059, 1080, 1101, 1122 |
| lasso | 0.740 / 0.739 | 0.470 / 0.448 | 0.230 / 0.189 | 0.610 / 0.784 | 1068, 1089, 1110, 1131 |
| dart | 0.780 / 0.769 | 0.550 / 0.575 | 0.220 / 0.218 | 0.440 / 0.577 | 1065, 1086, 1107, 1128 |
| hsic | 0.690 / 0.697 | 0.650 / 0.638 | 0.300 / 0.296 | 0.450 / 0.545 | 1071, 1092, 1113, 1134 |

### Figure 4 · Interaction detection

Use Table 6 published, compact_omega_value for the two endpoints and original_value for the standard model. The 1% row was available only in the [later interaction data](../analysis/gaps/interactions.csv). I draw every repository point from its rate column and check all overlapping rows against the ledger. The two endpoint settings also match [omega_conditions.csv](../output/omega-compact/omega_conditions.csv) lines 2–5, columns detection, hits, slots, cases. Rates use 200 individual decisions on 100 datasets, not 200 independent datasets.

| Model | Rows | SNR | Paper | This repo | Test cases | Paper line | Local rate line |
|---|---|---|---|---|---|---|---|
| omega-00-0 | 800 | 5 | 0.010 | 0.005 | 100 | [results.csv · 452](../output/compare/results.csv#L452) | [interactions.csv · 56](../analysis/gaps/interactions.csv#L56) |
| omega-00-0 | 1,000 | 20 | 0.090 | 0.000 | 100 | [results.csv · 453](../output/compare/results.csv#L453) | [interactions.csv · 63](../analysis/gaps/interactions.csv#L63) |
| omega-01-0 | 800 | 5 | 0.040 | 0.000 | 100 | [results.csv · 459](../output/compare/results.csv#L459) | [interactions.csv · 87](../analysis/gaps/interactions.csv#L87) |
| omega-01-0 | 1,000 | 20 | 0.300 | 0.000 | 100 | [results.csv · 460](../output/compare/results.csv#L460) | [interactions.csv · 94](../analysis/gaps/interactions.csv#L94) |
| omega-30-0 | 800 | 5 | 0.890 | 0.100 | 100 | [results.csv · 501](../output/compare/results.csv#L501) | [interactions.csv · 118](../analysis/gaps/interactions.csv#L118) |
| omega-30-0 | 1,000 | 20 | 1.000 | 0.210 | 100 | [results.csv · 502](../output/compare/results.csv#L502) | [interactions.csv · 125](../analysis/gaps/interactions.csv#L125) |
| main-0 | 800 | 5 | 0.970 | 0.955 | 100 | [results.csv · 529](../output/compare/results.csv#L529) | [interactions.csv · 25](../analysis/gaps/interactions.csv#L25) |
| main-0 | 1,000 | 20 | 1.000 | 1.000 | 100 | [results.csv · 530](../output/compare/results.csv#L530) | [interactions.csv · 32](../analysis/gaps/interactions.csv#L32) |

### Figure 5 · Prediction

Columns published, original_value and expanded_value. Read each line range in estimate, lo, hi order. The denominator for both schedules is TabPFN. For simulation, available and intended counts are original_n / original_expected and expanded_n / expanded_expected. [table9_estimates.csv](../output/verification/panels/table9_estimates.csv) lines 15 and 17 also give cases, bma_tab, lo and hi.

| Test | Paper | Full | Reduced | Local cases | File · lines |
|---|---|---|---|---|---|
| Simulation | 0.946 [0.936, 0.955] | 0.951 [0.941, 0.960] | 1.189 [1.163, 1.215] | 2,160 of 7,200 | [results.csv · 602-604](../output/compare/results.csv#L602-L604) |
| Observed OpenML | 1.325 [1.266, 1.391] | 1.227 [1.182, 1.274] | 1.386 [1.307, 1.472] | 350 | [results.csv · 831-833](../output/compare/results.csv#L831-L833) |

### Figure 6 · Generator draws

The paper’s comparator is Table 16, line 1122 of results.csv. In [design_D_by_weight.csv · 197-261](../output/verification/panels/design_D_by_weight.csv#L197-L261), select study = main, step = 80,000. Each dot is the auprc of one fixed generator over the same 72 cases. Line 197 gives seed 0. Lines 198–261 give seeds 1–64. Their mean, the original value and the count strictly above it agree with [design_D_sensitivity.csv · 5](../output/verification/panels/design_D_sensitivity.csv#L5). A change in the generator leaves the fitted predictor unchanged. I did not replace any primary estimate with a sensitivity result.

[Back to the README](../README.md)
