# SelectPFN · independent reproduction of arXiv 2610.21950v1

Bin Luo, *SelectPFN: Amortized Bayesian Variable Selection for Sparse Nonlinear Regression with Prior-Data Fitted Networks*. [Paper](https://arxiv.org/abs/2610.21950v1) · [Source archive](https://arxiv.org/src/2610.21950v1) · [Google Colab](https://colab.research.google.com/)

This project separates the typeset paper, consistency checks on published figures, and new experiments. Only the last group can demonstrate an independent experimental replication.

## Standard model results

**The standard model with seed 0 completed all 80,000 updates and all nine test series.** The [results report](../output/BILAN.md) distinguishes completed experiments, comparisons with limited test coverage and models trained with smaller batches. The experimental results still differ from the paper.

Several of the [50,990 evaluations](../output/verification/standard_overlap.csv) use the same data. Dataset fingerprints identify **19,490 distinct datasets** and **12,950 distinct prediction tests**. The prediction tests reuse datasets from the first group. The 10,000 calibration tasks have their own identifiers and count separately.

A model can finish every test before the comparison method does. In Table 9, for example, the standard model’s error on 7,200 predictions was 8.87% higher than that of the same network given the true active variables. The paper reports 8.7%. The [number of comparisons with TabPFN](../output/verification/panels/table9_estimates.csv) depends on the predictions available for both models.

## Which runs took place in parallel?

The [guide to the 20 tables and 6 figures](../EXPERIENCES.md) describes the hypothesis behind each experiment, which computations ran on Colab or on the Mac and how to interpret results from reduced training.

The [Colab training log](../output/verification/colab-main-0-paper-80000.json) records 10,320,375 simulated tables and 27,999,116,703 cells. The [final segment](../output/verification/segments/main-78870-80000.json) confirms that the inference weights match the final training weights exactly.

Across the **7,200 datasets in Table 1**, AUPRC was **0.7975** [0.7921, 0.8028] versus **0.754** [0.748, 0.759] in the paper. The model recovered the exact set of relevant variables in 1,762 cases, or 24.47% versus 19.2%. The [analysis of Tables 1, 15 and 16](../output/verification/main-80000/README.md) compares five checkpoints on the same datasets and reports results against twelve other methods. Design D accounts for about three quarters of the AUPRC gap relative to Figure 1. The weights the author used to generate responses for D are unknown.

To assess how much the generator matters, I varied the response network for 72 design D datasets while holding SelectPFN fixed. AUPRC reached **0.8071** with my original draw and averaged **0.7017** over [64 alternative draws](../output/verification/panels/design_D_paired.csv). The generator therefore affects ranking performance. Table 1 retains the original draw.

The generator also affects exact recovery. On [36 design D datasets with 800 observations](../output/verification/panels/design_D_recovery.csv), the original draw yielded 24 successes out of 36, or **66.7%**. The 64 alternative draws averaged **26.4%**. The main experiment retains the original draw’s 333 successes in 540 cases, or 61.7% versus 23% in the paper.

On the **2,400 reconstructed datasets in Table 3** with 20 predictors, the standard model achieved **0.9329** AUPRC versus **0.916** in the paper. In Table 20 the mean gain over LinearPFN rounds to +0.050 in both studies. The lower endpoints of the 95% intervals differ by 0.001. The [analysis of Tables 3 and 20](../output/verification/low-80000/README.md) gives results by design and paired comparisons with LinearPFN, DART and Lasso.

On the **3,000 datasets in Table 6**, the [50% detection threshold](../output/verification/sweep-80000/README.md) was 197.6 versus 249 in the paper. In the two highlighted settings, the standard model at 80,000 steps detected 191 and 200 of the 200 possible interacting variables, respectively. It found both variables together on 94 and 100 of the 100 datasets, respectively. Measuring the effect of the interaction weight requires separate training runs.

Across the **10,000 simulations in Tables 8 and 17**, all [ten observable groups](../output/verification/panels/final_calibration_strata.csv) met the 5% tolerance, as in the paper. Mean calibration error was **0.000673** versus 0.0005. AUPRC pooled over all variables was **0.6869** versus 0.691. The [Figure 4 counts](../output/verification/panels/final_reliability.csv) show that the two samples contain different numbers of variables.

[Tables 12 and 13 on OpenML](../output/verification/openml-80000/README.md) test different capabilities. On 1,400 datasets with simulated responses, AUPRC was 0.5658 compared with 0.517 in the paper. On 350 splits with observed responses, the ratio of SelectPFN’s prediction error to TabPFN’s was 1.227 versus 1.325. TabPFN had lower error in both studies.

Only the standard model with the first seed followed the original schedule with a target of 350,000 cells per update. The [training plan](../output/budget/training.csv) lists the schedules, seeds and network sizes for the other runs. I used the Mac to evaluate the Colab weights and to run the reduced experiments.

| Series | Planned updates | Target cells per batch | Goal |
|---|---:|---:|---|
| Standard, `main-0`, seed 0 | 80,000 | 350,000 | Evaluate the standard model after the original training schedule |
| Reduced, 17 runs including a separate `main-0` | 52,000 in total, including 4,000 for `main-0` | 16,000 | Cover the variants with 5% of the updates per model |
| Additional Gaussian process run | 100,000 with an evaluation at 25,000 | 16,000 | Assess the effect of longer training with small batches |
| Interaction frequency, Table 6 | 40,000 per variant | 16,000 | Compare five weights with a fixed seed, then measure variation across seeds |

A reduced model can be evaluated on as many cases as in the paper. For example, the 7,200 tests of `main-0` after 4,000 updates include the initial 720 cases. The [extended evaluations](../output/verification/panels/extended_results.csv) report estimates for the initial cases, the additional cases and the combined set. Training progress, test coverage and agreement with the published results are separate questions.

## Training the Table 6 variants on Colab

The [L4 notebook](../output/colab/omega/SelectPFN-omega-L4-30ba695c1062.ipynb) starts in an inactive mode. It includes the Python code and checks its digest before execution. Run `python -m scripts.build_omega` to rebuild it. The [protocol](../EXPERIENCES.md#table-6--effect-of-interaction-frequency) describes the order of the models and the planned comparisons.

Each segment produces a JSON receipt and a ZIP archive for each model. From the project root, check both with `python -m scripts.omega_records archive.zip receipt.json --sha256 DIGEST`. Use the digest displayed in Colab. Verify segments from the same network in execution order. The report separates small-batch models trained for 40,000 steps from the 2,000-step versions and the standard run.

The [Apple GPU fallback](../METHODOLOGY.md#apple-gpu-fallback-for-table-6) retains the 40,000-update schedule and the 16,000-cell target. After the first 100 updates on the Mac, the [0%](../output/verification/studies-compact-mlx-omega-00-0-100.json), [30%](../output/verification/studies-compact-mlx-omega-30-0-100.json), [12%](../output/verification/studies-compact-mlx-omega-12-0-100.json) and [3%](../output/verification/studies-compact-mlx-omega-03-0-100.json) variants had each processed 858 tasks and 1,655,878 cells. Their learned parameters differ. The archives record the hardware and remain separate from Colab exports.

## Recomputing results from saved measurements

For prediction on simulated data, [Table 9](../output/verification/panels/table9_estimates.csv) reports SelectPFN’s error divided by TabPFN’s. Over **2,160 shared datasets**, the model at 80,000 steps achieved a ratio of **0.9509** [0.9412, 0.9596]. The paper reports 0.946 over 7,200 datasets. SelectPFN had lower error in 126 of the 144 settings. The [initial breakdown by design](../output/verification/prediction-720/README.md) covers the first 720 datasets, which are included in this comparison.

On the **9,720 cases in Table 19**, I compared each network with ordinary least squares given the true active variables. The reduced model at 4,000 steps had 14.9% higher error than that baseline. The standard model had **10.7% lower error**. The [breakdown by design](../output/verification/panels/support_prediction_pairs.csv) favors the standard model in 11 of 18 groups. These summaries use the geometric mean of the error ratios.

The [paired comparison of the two runs](../output/verification/panels/support_prediction_training.csv) directly compares predictions at 80,000 and 4,000 steps. The `bma` column gives the error ratio when each model draws its own variable subsets. The `known` column gives the ratio when both models receive the true active variables. Both columns use the same cases, with counts in `cases`. A ratio below 1 means that the standard training schedule gave lower error.

For Table 7, the [five metrics at the first checkpoint](../output/compare/index.html#gp) compare the network at 25,000 steps with the exact probabilities on 2,000 test datasets. The [Gaussian process report](../output/gp-compact/index.html) gives intervals and counts. The [comparison file](../output/gp-compact/comparison.csv) retains the unrounded values.

The [checkpoint log](../CHECKPOINT.md) describes the latest verified runs. The [results report](../output/BILAN.md) and comparisons refer to the measurement archive identified by its digest in that report. Training resumed on 28 December 2026 from the standard model checkpoint at 53,330 updates. The numerical results still differ from the paper.

The [CPU notebook](../SelectPFN_Replay.ipynb) rebuilds the tables and figures without training. It requires `output/SelectPFN-records.zip` from the same release. The `archive_sha256` field in the [notebook manifest](../output/verification/replay_notebook.json) identifies the expected archive. From the project root, verify your local archive before loading it in the notebook.

```bash
(cd output && shasum -a 256 -c SelectPFN-records.zip.sha256)
python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("output")
expected = json.loads((root / "verification/replay_notebook.json").read_text())["archive_sha256"]
with (root / "SelectPFN-records.zip").open("rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != expected:
        raise SystemExit("The notebook and measurements belong to different releases.")
print("The notebook and measurements match.")
PY
```

The [GPU notebook](../output/colab/gpu/SelectPFN_GPU.ipynb) runs trials on an L4, G4 or T4 from the earlier checkpoint at 48,067 steps. It starts in an inactive mode. The command `python -m scripts.build_gpu` creates `output/colab/gpu/SelectPFN-GPU-48067.zip` from [the original checkpoint](../output/colab/a100/SelectPFN-A100-48067.zip). The [initial GP kit](../output/colab/compact/SelectPFN-GP-compact-4738.zip) corresponds to 4,738 steps. The [checkpoint log](../CHECKPOINT.md) lists the latest verified state for each series.

The repository contains the two initial A100 and GP kits, source code, notebooks and reports. The [GitHub draft release](https://github.com/MuPhi26761/selectpfn-reproduction/releases) `checkpoint-53330` corresponds to the notebook from 27 December. Its measurement archive has a digest starting with `20e6dd71a6f0`. Each release needs its own archive. The model archives referenced under `output/checkpoints/`, older checkpoints, Colab account records and computing environments remain on the local machine. The [dashboard](../output/budget/index.html) uses an aggregate log without the account balance. To use the interactive views, clone the repository and open the HTML files in a browser.

### L4 trials

The [L4 measurements](../output/verification/a100/index.html) and [protocol](../output/verification/a100/README.md) distinguish throughput on prepared batches from throughput including data generation. The directory retains its original name, `a100`. Each report identifies the GPU actually allocated. The comparison of 40 synthetic batches checks the inputs for each variant against the same fingerprints. The following command reviews the saved measurements without a GPU.

```bash
python -m scripts.gpu_dashboard --rate 2.73
```

Before importing a new L4 archive, run `python -m scripts.segment_chain ARCHIVE --previous STEP --sha256 DIGEST`. The check compares the latest checkpoint weights, optimizer state, counters and logs against the existing records.

On 28 December, the L4 completed the final 26,670 updates in eight segments from the checkpoint at 53,330. The command `python -m scripts.resume_notebook 53330 --limit 30` rebuilds the resume notebook and its kit from the verified local weights archive. Run `python -m scripts.l4_fit notebook 53330` to generate the notebook that runs successive segments on the L4. Each segment allows up to 60 minutes of training. The notebook checks continuity, cost and the digest of each export before proceeding. Verify each downloaded archive locally as well. These commands apply only to checkpoints before step 80,000.

A browser interruption can prevent the transfer. Retrieve the exports and their receipts from `/content` before releasing the runtime. Stopping the computation leaves the runtime connected. Billing continues until the runtime is released.

The recorded rate applies to the measured session. Before starting a new Colab run, check the rate for that session and the balance remaining under your spending limit. The [data comparison script](../scripts/input_parity.py) checks predictors, responses, relevance labels and subset draws separately. It records cross-machine differences while preserving the original data and model parameters.

## Project guide

| Start here | Contents |
|---|---|
| [Results report](../output/BILAN.md) | Findings, differences from the paper, experiment status and how to resume on Colab |
| [GPU performance](../output/verification/a100/README.md) | Paired trials and monitoring of the standard model with 350,000 target cells per batch in the [G4, L4 or T4 notebook](../output/colab/gpu/SelectPFN_GPU.ipynb). The [A100 notebook](../output/colab/a100/SelectPFN_A100.ipynb) preserves the initial version for verification. |
| [Budget Colab notebook](../SelectPFN_Budget.ipynb) | Recommended starting point. Previews all 17 models and 44 evaluation jobs. Includes a runtime allowance, resume and optional controls. |
| [CPU replay notebook](../SelectPFN_Replay.ipynb) | Recompute tables, figures and uncertainty from the matching records ZIP without another training run |
| [Longer main fit on Colab](../output/colab/SelectPFN_Continue.ipynb) | Optional French notebook to preserve the first 48,067 Colab updates, then reduce the batch target for the remaining 31,933 updates |
| [Tables and figures under the compute limit](../output/pdf/SelectPFN-comparison.pdf) | The adapted measurements above the paper's values, arranged by original table and figure number with internal links |
| [Budget dashboard](../output/budget/index.html) | Interactive coverage, paired estimates, and a Colab time calculator |
| [Results across schedules](../output/compare/index.html) | Look up any of 1,929 entries across training schedules. Includes each plotted point and available interval endpoint, with an [unrounded CSV](../output/compare/results.csv). |
| [Adapted comparison](../output/budget/report/index.html) | Published and measured values with the original denominators |
| [Expanded evaluation](../output/extended/index.html) | Completed evaluations of reduced models with the original number of replicates, plus comparison methods at the available sample counts |
| [Change with sample size](../output/verification/panels/extended_results.csv) | Initial, additional and combined estimates with the same weights |
| [Training checkpoints](../output/verification/panels/checkpoint_pairs.csv) | Matched comparisons against reduced seed zero and between consecutive saved checkpoints |
| [Main grid](../output/verification/panels/full_main_grid.csv) | The first 720 cases, the other 6,480 and the combined 7,200-case estimate for each completed fit |
| [Repeated samples of 720 cases](../output/verification/panels/full_main_blocks.csv) | Measured variation over ten disjoint, balanced panels using the same models and control methods |
| [Results by table and figure](../output/budget/report/adapted_coverage.csv) | Measured points, uncertainty bounds and sample sizes, with a separate count of out-of-range detection thresholds |
| [Three training seeds](../output/budget/report/training_seeds.csv) | Results on the same simulation grid, between-fit variability and intervals conditional on these three fits |
| [Budget coverage](../output/budget/report/panel_coverage.csv) | Actual and planned jobs, ensemble settings, case identifiers, precision and weight digests |
| [Predictive comparisons for Table 19](../output/verification/panels/support_prediction_pairs.csv) | Model-averaged, oracle and least-squares errors against the same held-out observations, by design and training size |
| [Verified run status](../output/verification/REPRODUCTION.md) | Coverage by table, restored training steps, and the estimates matching every associated uncertainty statistic |
| [Colab notebook](../SelectPFN_Colab.ipynb) | Training, controls, evaluation, comparison and export. The source is embedded. |
| [Colab studies](../SelectPFN_Studies.ipynb) | Multiple training and evaluation runs with timed exports and verified restoration |
| [Small GP experiment](../SelectPFN_GP.ipynb) | Table 7 preview, training to 25,000 and 100,000 updates and evaluation at both milestones |
| [Training plan](../output/report/training_plan.csv) | All 17 training schedules and a fresh or resumed one-hour CUDA command for each |
| [Experiment checklist](../output/report/jobs.csv) | Coverage and commands for all 90 evaluation and numerical jobs, including missing files |
| [Independent report](../output/pdf/SelectPFN-independent.pdf) | Measurements, limitations and a table-by-table guide |
| [Live Colab check](../output/verification/colab.json) | CUDA run on an A100, verified against the CPU check on identical data |
| [Transfer test](../output/verification/cli_model_restore.json) | Verified transfer from the single-model export to the multi-model format, including 37,158 control records |
| [Local continuation](../output/verification/metal_continuation.json) | Ten full-size updates on Apple Metal from the saved Colab state, in a separate directory |
| [Experiment report](../output/report/index.html) | Per-method coverage, measurements and six figures with paired reference points |
| [Numerical comparison](../output/report/comparison.csv) | One row per published value, with its dataset count and status |
| [Grouped comparison](../output/verification/metric_groups.csv) | One row per reported estimate with separate flags for its uncertainty statistics |
| [Agreement across schedules](../output/verification/precision_by_schedule.csv) | Point estimates, complete intervals and original-scale matches by report and table |
| [Intermediate model](../output/interim/index.html) | Separate results from the main model after 36,662 of 80,000 training steps |
| [Intermediate estimates](../output/verification/interim.csv) | Performance by grid and signal design with case counts and bootstrap limits |
| [Intermediate calibration](../output/verification/intermediate_calibration.json) | Precision and calibration over 10,000 held-out tasks, with [observable groups](../output/verification/intermediate_calibration_strata.csv), [binning and ties](../output/verification/intermediate_calibration_bins.csv) and [reliability points](../output/verification/intermediate_reliability.csv) |
| [Intermediate real responses](../output/verification/intermediate_response.json) | Model averaging and selection on all 350 real responses, with [per-case checks](../output/verification/intermediate_response_cases.csv) and [source comparisons](../output/verification/intermediate_response_groups.csv) |
| [Matched predictions](../output/verification/prediction_groups.csv) | A first replicate of the 144 settings in Table 9 with [per-setting scores](../output/verification/prediction_pairs.csv) and [checks](../output/verification/prediction_pairs.json) |
| [Design D sensitivity](../output/verification/response_draws/variation.csv) | 8,060 evaluations of one frozen model with 65 response networks, with [scores per draw](../output/verification/response_draws/by_seed.csv) and [pairing checks](../output/verification/response_draws/checks.json) |
| [Repeated tree fits](../output/verification/panels/tree_replay.csv) | Selection-only fits checked with the R package's default empty test matrix |
| [Sensitivity panels](../output/verification/panels/sensitivity_status.csv) | Paired diagnostics, independent of the primary scores, including the number of cases in each snapshot |
| [Real-response decomposition](../output/report/response_components.csv) | Contribution of each source to the log RMSE ratio and the result if that source were left out |
| [Real-response groups](../output/report/response_breakdown.csv) | RMSE, average selected set size and null fractions for each source and training size |
| [Short interaction sweeps](../output/short/omega_diagnostic.csv) | Probability and ranking diagnostics from reduced training, with [paired differences](../output/short/omega_contrasts.csv) |
| [Compute usage](../output/verification/colab_estimates.csv) | Connected-time estimates at sampled Colab counters, distinct from a settled bill |
| [Colab budget](../output/verification/a100/allowance.json) | Estimated use and remaining allowance for this project, excluding account balance information |
| [Training stream audit](../output/verification/stream_check.csv) | Per-update batch sizes replayed independently of the saved optimizer, with separate evidence for counters seen only on screen |
| [Run coverage](../output/report/coverage.csv) | Recorded cases per method, checkpoint hash, precision and schedule flag |
| [Text and appendix](../output/report/prose.csv) | Additional numerical claims and experiments |
| [Method choices](../METHODOLOGY.md) | Data generation, architecture, comparisons and limitations |
| [Paper rebuilt from TeX](../output/pdf/SelectPFN-rebuilt.pdf) | All 59 pages with the original published values and plots |
| [Render comparison](../reference/render_audit.json) | Page-level pixel and text checks against the supplied PDF |
| [Source consistency](../reference/secondary_checks.csv) | Checks using the published numbers alone |
| [Rounding audit](../reference/implied_counts.csv) | Possible integer success counts implied by tables. These are constraints on the source. |
| [Notebook verification](../output/verification/notebook.json) | Two local Jupyter executions with the same checkpoint directory |

## What counts as a match

The checklist covers 510,498 requested records. This total includes 114,000 generator checks and separate method results on shared datasets. A completed grid indicates that the full requested number of records is present at the specified scale. Only the numerical comparison can establish agreement with a printed value. The checklist commands use a separate `runs/paper` workspace. They can resume a compatible run in that directory. The study inputs, archived checkpoints, records and interactive comparison are described below.

The checker compares each measured estimate, uncertainty endpoint or printed inequality to its published precision. Counts and denominators are tracked separately. A smaller training schedule, fewer ensemble members, fewer prediction draws, missing settings or unfinished replicates preclude a full metric match. Several numbers appear more than once in the paper. These entries are compared separately and are statistically dependent.

The author states that the dataset seed is a hash over six fields. The serialization, hash algorithm, conversion to an RNG seed and design D weights are unspecified. Appendix C names three reporting scripts. The v1 source archive contains the manuscript, bibliography and vector figures. The experiments here use a fresh implementation with declared assumptions. The checked public materials did not supply the original SelectPFN code, per-task records or trained weights. Replicates use fixed seeds independent of the desired answer. Reruns after a code correction must use a separate results directory when they alter the data or estimator.

## Running within a compute budget

[SelectPFN_Budget.ipynb](../SelectPFN_Budget.ipynb) embeds the source. Open it in [Colab](https://colab.research.google.com/) with **File → Upload notebook**. Run all cells unchanged to preview the commands on CPU. This preview starts no training.

1. For a live segment set **profile** to `budget`, **panel** to `balanced`, **stage** to `pipeline` and **models** to the desired runs or `all`. Use `main-0` first to obtain a broad comparison. A `core` panel covers all settings with fewer repetitions and can be extended later. Uncheck **dry_run** only when ready.
2. In the Colab resource panel, read the current rate. Set **displayed_units_per_hour** and **units_for_this_runtime** to the actual rate and an amount within the remaining cumulative allowance. Include setup time already spent on this runtime. **session_minutes** bounds a single segment. With the example rate of 1.32 units per hour, 45 minutes of work costs roughly 0.99 units before setup, saving and idle time. The notebook estimates running time and cannot enforce an account billing cap. Keep a reserve.
3. Retain the exported ZIP and its SHA-256. For a new runtime use the same profile and supply the digest in **resume_sha256** to upload the trusted ZIP. Reports and raw snapshots are distinct archives. Completed model checkpoints can also be imported using the model-only archive described below. To avoid idle charges, use **Runtime → Disconnect and delete runtime** after confirming a complete download. On a kernel restart, deduct time already used.
4. To add comparisons, set **stage** to `baselines`, `controls` or `numerics`. The corresponding study and method fields are listed in the notebook. Conventional CPU controls can run without an accelerator. Use `report` to export tables from available records. The [case plan](../output/budget/panels.csv) names the exact subset for each study, and the [training plan](../output/budget/training.csv) gives the simulated task and cell counts. See [methods](../METHODOLOGY.md#resource-limited-replication) for assumptions and interpretation.

The model panel reduces training to 52,000 updates across 17 schedules and evaluation to 28,936 records across 44 jobs. It retains the two GP checkpoints, all prior weights and training seeds, every original design setting, the maximum table sizes and 64 draws for prediction. The [adapted status](../output/budget/report/panel_summary.json) counts these cases separately. An original training schedule and the earlier shape-capped pilot also have their own result directories. Increasing the budget by expanding a panel never changes an already trained model.

To estimate progress, enter the model, last saved update and recent `s/step` from Colab into the [session calculator](../output/budget/index.html#plan). Check the pace again after each third of the main training schedule. Later phases can sample wider inputs. The training minutes in the checkpoint table come from observed runs on the named backend. Use measurements from your allocated GPU for a Colab estimate.

The adapted report includes the original-scale toy problem, moment estimates, prior audit and OpenML data checks. These four numerical experiments are independent of the training schedules. Both reports use the very same 116,168 records. The 86 reduced jobs cover the remaining experiments. For a balanced panel that has been frozen with `scripts.budget_panel`, run `python -m selectpfn.report --root PATH_TO_PANEL --out NEW_REPORT --family-panel balanced --verify-rounding` to include the adjusted tests for complete families. This command leaves full-scale denominators in place.

The top-level notebook is the exact CPU-default file used for the live Colab validation. To generate the smaller panel's Holm tests inside Colab, use the [updated reporting edition](../output/colab/reports/SelectPFN_Budget.ipynb) with the same training and evaluation settings. It has a separate [local execution check](../output/verification/budget_report_build.json). Both versions start in preview mode. The original file remains available for the two hash-checked launchers. To build a new edition without overwriting it, use `python -m scripts.build_budget --out runs/reports/SelectPFN_Budget.ipynb`.

### Verifying a Colab run

The budget notebook writes `SelectPFN-studies-budget-<timestamp>.zip` and prints its SHA-256 digest. Use the digest from the live notebook to check a downloaded archive before restoring it. The verification checks the training plan and log, parameters, optimizer state for a partial run, stored case identifiers and the link from each evaluation to its model.

```sh
python -m scripts.check_studies "$ARCHIVE" --profile budget --sha256 "$DIGEST"
```

Two optional Colab cells document the tests on a runtime already hosting the original schedule. Both are disabled by default. For a fresh runtime use the self-contained notebook above.

* [Separate training test](../output/colab/budget_cell.py) verifies the file digest of the uploaded local notebook. It uses a separate directory and variables, with no writes to the original training folder. Its allowance and connection time describe the validation session. Enter the corresponding values for any other session. The [local integration test](../output/verification/budget_runtime.json) verifies the isolation on a 12-update model.
* [Evaluation from an original checkpoint](../output/colab/paired_evaluation.py) requires the SHA-256 of the final weights. It works from a copy of the weights and logs. Evaluate the balanced panel first and expand to the paper panel as time permits. The [evaluation test](../output/verification/paired_evaluation.json) checked rejection of unverified weights and reuse of all nine sets of tiny test records.

## Continuing the original model on a G4, L4 or T4

1. Prepare the project environment, run `python -m scripts.build_gpu` and verify the ZIP against [the recorded digest](../output/colab/gpu/SelectPFN-GPU-48067.zip.sha256). The model implementation, checkpoint and optimizer are shared across accelerator choices. The device-specific code is in `scripts/a100_benchmark.py`, `scripts/a100_run.py` and `scripts/a100_session.py`.
2. Import [the GPU notebook](../output/colab/gpu/SelectPFN_GPU.ipynb) into a private Colab workspace. Check the actual accelerator and its hourly rate under Resources. Set the device, rate and remaining session allowance, and upload the ZIP to the empty runtime. The elapsed-time guard starts when the cell first runs. Track connection overhead, transfers and idle time separately.
3. At 48,067 steps and zero minutes run `bench`, verify its download, then `flow`. Use `python -m scripts.a100_audit --kit output/colab/gpu/SelectPFN-GPU-48067.zip --paired PAIRED_JSON --expected PAIRED_SHA256 --flow FLOW_JSON --fsha FLOW_SHA256` with the two downloaded files and digests printed by Colab. For the first analysis omit the last two options. The historical folder `output/verification/a100` holds the analysis for the actual GPU. Use a separate working copy for each benchmark.
4. After confirming the checks, run `train` for a bounded segment. Preserve every export, compare its checksum and verify its counters before continuing. A T4 retains the previous FP16 gradient scaler. G4 and L4 use BF16. The optimizer still advances once per full batch.
5. To inspect results, run `python -m scripts.a100_report`. Recovery bundles for a new runtime require a local verified segment and both measurement files. `python -m scripts.a100_recovery build STEP` checks their lineage. The recovery cell requires the same GPU, software and CPU capacity as the validated runtime. Always save the latest export before releasing a runtime.

## Colab for the original schedule

1. Open [Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select `SelectPFN_Colab.ipynb`. Run all cells unchanged to test the pipeline on a small example. No external model is needed for this check.
2. For training, choose a GPU runtime and set `profile` to `paper`, `stage` to `train` and `model_run` to `main-0`. Opt into `save_to_drive` to persist long runs. The default scratch area is lost on runtime reset. Use a storage location that you control.
3. Set `session_minutes` to leave time for saving. After disconnects rerun the same configuration. A session limit is checked between updates or finished datasets. The largest update, a compilation, or an exact enumeration may take longer than the remaining budget.
4. Choose `evaluate` once a checkpoint is complete. Repeat for the other models, or select `model_run = "all"`. Run `controls`, `baselines` and `numerics` for the comparisons. `report` rebuilds the comparison ledger from the selected profile. The `all` stage with `model_run = "all"` schedules the complete campaign. Use `dry_run` to inspect it before executing.
5. The notebook keeps training, evaluation shards and diagnostics under the profile directory. The optional export cell can include the training states. Move the entire profile when changing storage. Different evaluators may use disjoint zero-based shards with a common shard count. Allow only one writer per checkpoint directory or shard.

The paper profile requests 1,040,000 optimizer updates across 17 training runs. The main and large models alone took the author about 4.9 and 17.8 hours on an RTX 4090. These timings do not predict [Colab availability or session duration](https://research.google.com/colaboratory/faq.html). Each profile has its own output directory.

| Profile | Scope | Target cells per update |
|---|---|---:|
| `check` | Tiny two-layer plumbing test, 12 updates | 1,600 |
| `short` | Paper widths and depths, one twentieth of the updates, at most 400 rows and 100 original predictors | 4,096 |
| `budget` | Same architectures and task limits, one twentieth of the updates, fixed evaluation panels | 16,000 |
| `compact` | Same widths, depths, curricula and update counts as the research runs | 16,000 |
| `paper` | Reconstruction using the midpoint of the reported 300k to 400k range | 350,000 |

Lowering `microbatch_cells` saves memory by splitting a batch of tasks while retaining the planned gradient average. The size of an individual table is preserved. The compact profile reduces the number of tasks per update and is labelled accordingly. The model fixes the attention masks and physically removes unselected columns before prediction.

## Local setup

Run from the root of this project using Python 3.11 or newer. Python 3.12 was used for local validation. A C++17 compiler and BLAS/LAPACK development files enable the fast numerical paths. The optional R environment contains the packages used by the linear and tree baselines. Compatible package ranges are in [pyproject.toml](../pyproject.toml) and the main versions used locally are in [requirements-lock.txt](../requirements-lock.txt). The notebook retains Colab's preinstalled PyTorch build.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q
python -m selectpfn.plan --work runs --profile check --stage all
python -m selectpfn.plan --profile paper --stage all --run all --dry-run
```

For optional controls, install `.[baselines]` with pip and put `Rscript` on the path. The code also looks under `.r/bin`. The following separate R environment leaves the Python interpreter unchanged.

```sh
conda env create --prefix "$PWD/.r" --file r-environment.yml
python -m pip install -e '.[baselines]'
python -m selectpfn.resources
```

[OpenML](https://www.openml.org/) parquet files and the [LinearPFN](https://huggingface.co/schiekiera/LinearPFN) and [TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) weights are fetched on demand and verified by SHA-256. Their licenses and conditions continue to apply. Set `PFN_ASSETS` to change the weight cache. The `apple` extra enables an optional MLX backend on Apple Silicon.

## Commands

```sh
python -m selectpfn.plan --work runs --profile paper --stage train --run main-0 --device cuda --minutes 300
python -m selectpfn.plan --work runs --profile paper --stage evaluate --run main-0 --study main,low
python -m selectpfn.plan --work runs --profile paper --stage controls --methods lasso
python -m selectpfn.plan --work runs --profile paper --stage baselines --study main --methods dc,hsic
python -m selectpfn.plan --work runs --profile paper --stage numerics --study toy,gp
python -m selectpfn.plan --work runs --profile paper --stage report
```

The local experiment files supplied with the project use the lower-level CLI and live directly under `results/`. To recompute their report and to inspect examples of individual runs, use these commands.

```sh
python -m selectpfn.report --root results --out output/report
python -m selectpfn.bench --study main --methods lasso,enet,mcp,scad --root results
python -m selectpfn.bench --study support --methods ols --root results
python -m selectpfn.numerics toy --root results
python -m selectpfn.evaluate --study knockoff --method rf --root results
```

For a frozen checkpoint, use `python -m selectpfn.evaluate --checkpoint PATH --study recommended --root NEW_FOLDER`. The evaluator binds measurements to the state digest. To pause a local run create a file called `PAUSE` in the training directory or results root. For a single baseline use a file such as `results/known/lassonet.PAUSE`. Move the file away before resuming. Apple laptops also stop cleanly when running on battery at or below 19%.

### Compare predictions on common settings in Table 9

The [Table 9 estimates](../output/verification/panels/table9_estimates.csv) group paired prediction errors by design, row count, column count, correlation and signal-to-noise ratio. Within each of the 144 settings, divide the mean SelectPFN RMSE by the mean TabPFN RMSE. The reported aggregate is the geometric mean of these [144 ratios](../output/verification/panels/table9_settings.csv). Resample the settings for the interval. The [per-dataset diagnostic](../output/verification/panels/tab_prediction_pairs.csv) takes ratios before grouping and can give a different answer when settings have multiple replicates.

The eight-estimator TabPFN control starts with a single complete grid in `results/prediction`. For the local MLX extension, keep this initial grid intact and extend a copy under `runs/tab-prediction-5/results/prediction`. The directory name stays fixed as the number of replicates increases. The [refresh command](../scripts/refresh.py) selects the largest completed grid of 1, 5, 10, 15, 20, 30, 40 or 50 replicates. It checks the original records byte for byte, fixes the reference before building the reports, and limits each comparison to the replicates available for both models. It verifies the simulation seeds, the training and test fingerprints, and the model identities. The [prediction checks](../scripts/tab_prediction.py) leave the live files intact.

Two measures can use all 7,200 SelectPFN cases even when TabPFN covers fewer cases. One compares the model selected at the 0.5 inclusion threshold with the same network given the true active set. The other scores the predictive distribution averaged over 64 subset draws using the continuous ranked probability score. The [summary](../output/BILAN.md) reports the sample sizes separately.

Run `python -m scripts.prediction_identity` with the matching `output/SelectPFN-records.zip` and manifest to [check the splits](../output/verification/prediction_identity.json) on CPU. For each completed prediction grid, the [checker](../scripts/prediction_identity.py) regenerates both splits from the seeds, compares the inclusion probabilities with the selection experiment, and checks the TabPFN fingerprints and noise scale on all shared cases. This verifies consistency within the reproduction. The author’s original simulation hashes remain unavailable.

### Check the held-out samples in Table 19

The early least-squares results include training fingerprints. To recover the held-out fingerprints, we reran each least-squares fit with the active predictors and an intercept on the same simulation grid. This command uses a separate directory and one CPU worker.

```sh
python -m selectpfn.bench --study support --methods ols --root runs/ols-replay/results --jobs 1
```

During a [report refresh](../scripts/refresh.py), the [paired check](../scripts/support_prediction.py) requires identical original errors and seeds for all 9,720 fits before comparing models. It matches both the training and test fingerprints, the response noise scale, the model checkpoint and 64 subset draws. It retains complete blocks of 1, 5, 10, 20 and 30 replicates per configuration. Only the last block reaches the article’s sample size. The first 324 cases belong to every larger block. The aggregate ratio and its paired interval supplement the 18 design-by-sample-size rows.

## Rebuild and audit the manuscript

With TeX Live, `pdflatex` and the `paper` extra installed, these commands rebuild the PDF, extract all numerical targets, and perform the secondary consistency checks. Supply the v1 PDF as the only argument. The two input digests are fixed. The source archive is fetched if it is absent.

```sh
python scripts/rebuild.py /path/to/2610.21950v1.pdf
python scripts/extract_targets.py
python scripts/figure_data.py
python scripts/source_crosscheck.py
python scripts/rounding_audit.py
python scripts/build_notebook.py
python scripts/build_studies.py
python -m scripts.build_gp
python scripts/test_notebook.py
python -m scripts.test_studies
python -m scripts.test_gp_notebook
```

The TeX rebuild retains the original figure files. One change to available list space on page 56 matches the hosted layout. The arXiv imprint on page 1 is copied from the supplied PDF. The comparison uses PyMuPDF at 144 dpi and checks extracted text on every page. PDF object order, metadata and file bytes can differ. This manuscript copy is for the user's reference. No author release of the experimental software is implied.

## Verify experimental records and cloud transfers

From this project directory, the following commands recheck the raw data and reproduce the CPU–CUDA comparison. The raw cloud check contains the staged training log, evaluations and report. The optional time-limited continuation adds GPU performance measurements, uses available device memory and can run CPU controls concurrently.

```sh
python scripts/check_runs.py
python scripts/test_rows.py
python scripts/check_colab.py output/colab/SelectPFN-check-results.zip --local output/colab/CPU-check --out output/verification/colab.json
```

Use `python scripts/import_segment.py PATH_TO_TRAINING_EXPORT.zip --profile paper --run main-0 --bundle` for a training export containing checkpoints. It keeps a separate snapshot of the training state for each step, verifies the optimizer and the counts, and writes a single-run ZIP under `output/checkpoints/`. Upload that single-run ZIP with the notebook’s `import_resume_bundle` option. Choose the same profile as the checkpoint.

The [control audit](../output/verification/records.json) includes a SHA-256 digest for every raw comparison file it checked. The [manifest](../output/verification/record_manifest.json) names the frozen inputs used by each report. Under [host audits](../output/verification/hosts) the matching snapshot directory holds `snapshot_audit.json` for the controls and `short_audit.json` for short-model evaluations. The CPU and GPU training logs, timing measurements and shorter schedules provide separate evidence. `scripts/rounding_audit.py` works exclusively on the publication and never changes the run records.

## Multiple models in one session

For Table 7 alone, the [dedicated GP notebook](../SelectPFN_GP.ipynb) opens in preview mode. Clear **dry_run** on a GPU to start a 45-minute segment. The final cell continues from the stored update, evaluates the first checkpoint before fitting the next phase and downloads a ZIP. Its [test record](../output/verification/gp_notebook.json) distinguishes the paper preview from the small two-stage software check. Use a separate runtime or directory when changing precision between evaluations.

The original Colab copy predates the automatic hardware check. In that version only, the [T4 compatibility cell](../output/colab/native_precision.py) runs after source extraction and before training. It selects scaled FP16 training on the T4 and FP32 evaluation. The three notebooks here include this handling by default. A smaller microbatch controls peak memory while the full task batch remains unchanged.

[SelectPFN_Studies.ipynb](../SelectPFN_Studies.ipynb) is a second standalone notebook. It uses the same implementation for groups of models, with optional CPU comparison workers. The default profile is `short`. Running the notebook starts up to 45 minutes of training. A connected GPU can consume compute units even when no training cell is active. Set `dry_run` to preview the jobs. The `ranking` and `prediction` stages can run separately. Prediction uses 64 draws for each case. The `evaluate` stage schedules both groups after the selected checkpoints exist.

This companion downloads a snapshot of the profile at the end of the session. A snapshot contains completed inference weights and the latest optimizer state for each unfinished model. To restore it, choose the original profile and enter the exported SHA-256 in `resume_sha256`. For ordinary use of one checkpoint, use the primary notebook with the individual resume ZIPs from `output/checkpoints/`.

For a limited budget, set `stage = "pipeline"` and list the models in priority order, for example `models = "main-0,gp"`. The notebook evaluates each saved milestone before starting the next fit. In the paper profile that sequence is 80,000 main updates, the main evaluations, 25,000 GP updates, the first GP evaluation, a further 75,000 GP updates and the final GP evaluation. A single time limit applies to the whole sequence. Each stage can span multiple sessions. The default `train` and the training-first `all` modes remain available.

## Moving a timed Colab session to a fresh runtime

Keep the SHA-256 printed at export. In the local edition of the primary notebook, **import_training_export** imports the model, training history and concurrent comparison files from a training ZIP. Choose a fresh runtime, the same profile and the same model. Fill **bundle_sha256** with the original 64-character hash. Choose **train**, enable **profile_gpu_memory**, set the time budget and any desired **concurrent_controls**, then upload the archive when prompted. This transfer expects a single-model training export before the model has been evaluated. The smaller single-model ZIP uses **import_resume_bundle** instead. Turn off the import flag after the first successful transfer.

The command-line equivalent is

```sh
python scripts/restore_host.py output/colab/main-0-paper-7698.zip \
  --sha256 48df5cf445c8b034cba2968d005737b9e30caa8ad2a3b059ca40ff0fac1b0ec5 \
  --work runs/restored --profile paper --name main-0
```

The first live migration was checked with 7,698 training updates, 1,353,234 simulated tasks and 5,732 CPU comparison cases across six study files. The restored training and comparison directories matched the originals byte for byte. The verifier checks the entire batch count sequence against the generator, reads optimizer tensors on CPU and refuses to replace a different run. The GPU measurements are in [cuda_segments.csv](../output/verification/cuda_segments.csv). Elapsed training time excludes idle and setup time. [The project budget](../output/verification/a100/allowance.json) estimates unit use from connected time at the displayed rate. Use the Colab balance to check actual charges.

For the previously uploaded edition that predates the new transfer option, `scripts/host_kit.py STEP` prepares a transfer ZIP after `scripts/import_segment.py` verifies the raw download. Its companion cell is [restore_cell.py](../output/colab/restore_cell.py). Use it only with a trusted ZIP and a separately verified digest. The local notebook can read the original training export directly without this helper.

### Using Google's Colab client

[Google's official Colab client](https://github.com/googlecolab/google-colab-cli) can run the Studies notebook in a named session. Version 0.8.1 exposes `colab usage` for the available balance and rate and `colab sessions` for active runtimes. The client requires its own Google authorization. The local preparation step below uses no credentials and starts no runtime. It needs the trusted original training export. The single-model ZIP from `output/checkpoints` omits the control records and has a different file layout.

```sh
python -m scripts.cli_colab output/colab/main-0-paper-36662.zip \
  --sha256 8b734acb0bc21aae702663a770636ca7c3dbfe8af2ffd15da426ebca935aeb4a \
  --minutes 35 --models main-0,gp --controls linear=2,rf=3,lassonet=3 \
  --out tmp/cli-programs --preview
```

The generated files contain the same program and settings as the Studies notebook. Preview mode checks the restore and lists planned jobs. Omit `--preview` when preparing an actual training segment. Use `--kind studies` for a subsequent multi-model export, together with its filename and checksum. Start from a fresh workspace for each restore. Use `run.py` again to continue within the same workspace.

For an existing authorized GPU session named `selectpfn`, upload the archive to the kernel working directory. The example assumes the Colab working directory is `/content`. Confirm it first. The session continues to consume units while the notebook is idle. Check the balance and allow time for the transfer before the planned stop.

```sh
colab usage
colab sessions
colab exec -s selectpfn --timeout 180 <<'PY'
from pathlib import Path
print(Path.cwd())
PY
colab upload -s selectpfn output/colab/main-0-paper-36662.zip /content/main-0-paper-36662.zip
colab exec -s selectpfn --timeout 600 -f tmp/cli-programs/restore.py
colab exec -s selectpfn --timeout 600 -f tmp/cli-programs/run.py
```

The live program prints a dated ZIP filename and its digest. If an extra snapshot is needed after a segment, execute `export.py` while the workers are stopped. Download with `colab download -s selectpfn /content/FILENAME.zip FILENAME.zip`, replacing both filenames. Verify the transfer with `python scripts/check_studies.py FILENAME.zip --profile paper --sha256 DIGEST`. Use `colab stop -s selectpfn` when finished and confirm release with `colab sessions` and `colab usage`. A client timeout can leave a worker running. Check its state before repeating a command.

The [local check of these programs](../output/verification/cli_check_continuation.json) restored a small multi-model test export and extended it to 20 measurements. It used the cached public OpenML files. A separate [paper-profile transfer](../output/verification/cli_model_restore.json) restored the 36,662-step training archive, previewed the full pipeline and exported it without training. All 29 state and comparison files were recovered byte for byte. The original notebook's runtime text log remains in the source ZIP. These tests ran locally and did not allocate a Google runtime.

### Checking the same training state on Apple Metal

The isolated run in `runs/metal-recovery` restored the original 36,662-step CUDA state. It continued for ten optimizer updates using the full schedule, BF16 computation and at most 64,000 cells per microbatch when a single task fit that limit. It processed 1,539 more tasks and 3,477,849 cells in 74.48 training seconds. The [check](../output/verification/metal_continuation.json) verifies the previous log, recomputes the entire sampling schedule and compares the weights and both Adam moments before and after. The result tests transfer between two devices. The original CUDA checkpoint remains the starting point for further Colab training. Neither the ten Apple updates nor their runtime contributes to the Colab totals.

### Repeating the design D comparison

The first two replicates of every design D setting give 72 simulated main cases, 24 low-dimensional cases and 28 known-truth cases. The 65 signal networks match the seeds 0 through 64 in the OLS study. Each network is fixed across all datasets. `python -m scripts.weight_draws` uses the saved intermediate weights and Apple Metal. Use `python -m scripts.weight_draws --audit --out output/verification/response_draws --source PATH_TO_INTERMEDIATE_RESULTS` to check the stored network outputs on CPU. The source directory contains the archived intermediate results for `main`, `low` and `known`.

The audit reproduces all dataset fingerprints and rechecks covariates, active supports and standardized errors across the 65 draws. It recalculates metrics using the archived inclusion probabilities. The average over alternate response networks is a diagnostic. The primary analysis always retains seed 0.

After verifying the 80,000-step training archive and completing the balanced `main`, `low` and `known` evaluations, repeat the same diagnostic with `python -m scripts.weight_draws --step 80000` and `python -m scripts.weight_draws --step 80000 --audit`. Each checkpoint has a separate directory. The next report freeze includes only audited draws. The [replay summary](../output/verification/panels/design_D_sensitivity.csv) separates the sensitivity measurements from the [main comparison](../output/verification/panels/main_designs.csv) over all 7,200 cases.

When both audits are complete, the replay adds `design_D_paired.csv`. The two checkpoints share a generator for each seed. The calculation uses exactly two replicates of each setting from all four designs, so the main, low-dimensional and real-covariate samples contain 288, 96 and 112 cases per seed. The mean over the 64 alternative generators describes sensitivity on those cases. The primary result keeps the initial generator and all planned cases.

## Statistical and numerical checks

Run these commands from the project directory once the corresponding data files are present. They cover published values, numerical benchmarks, probability laws, precision and the consistency of saved records.

```sh
python scripts/source_crosscheck.py
python scripts/rounding_audit.py
python scripts/graphic_checks.py
python scripts/meta_law.py
python scripts/gp_eigencheck.py
python scripts/gp_ard_check.py
python scripts/gp_reliability.py
python scripts/gp_controls.py
python scripts/knockoff_audit.py
python scripts/gp_precision.py runs/short/checkpoints/gp/model-1250.pt
python scripts/check_runs.py --root results
```

The [calibration count audit](../output/verification/meta_counts.csv) treats the dataset as the sampling unit. The [GP validation](../output/verification/gp_spectral.json) uses an independent spectral solver. [Precision diagnostics](../output/verification/gp_precision_gp-25k_1250.json) record the actual optimizer step and training profile. Method labels such as `gp-25k` identify the reference row. Always check `step` and `full_schedule` in the metadata before interpreting that row.

The local replays preserve the two original notebook uploads in `output/colab/`. The primary source digest at upload began with `2018f6dcc9c4`. The top-level notebooks include later reporting, validation and restore improvements. The extra code cells for recovery and continued evaluation of the original upload are in `output/colab/restore_cell.py` and `output/colab/studies_cell.py`. New runs can use the tools in the top-level notebooks directly. As a separate portability check, `python scripts/test_live_batch.py` loads the earlier uploaded source, tests the additional batch cell with a small CPU model, downloads the public validation data and audits a fresh extraction of its export.

To reproduce the combined comparison, use a separate directory with the exported CPU records for a given Colab checkpoint. For example, after importing the training export at 7,698 steps and preparing the local results, run

```sh
python scripts/compare_hosts.py runs/colab/main-0-paper-7698/paper/results \
  --verify-rounding --snapshot runs/combined/recheck/results \
  --out output/verification/hosts/recheck
python -m selectpfn.report --root runs/combined/recheck/results \
  --verify-rounding --out output/recheck
```

The exact contents depend on the input record files. Every snapshot lists which machine provided which study and method. The paired comparisons reject any unexplained difference in the input data. The optional rounding test requires both cryptographic fingerprints to be recovered from a locally regenerated dataset. The [methods](../METHODOLOGY.md) explain the allowed discrepancies.

In a working tree containing the original fits, `python -m scripts.refresh my-snapshot --export main-0-paper-36662` freezes the available records and rebuilds both reports, the PDF and the two archives. Use the name of an imported study directory in place of the training directory when model evaluations are available. Each new set of results needs a new snapshot name. Use `--resume` to rerun the report and export steps on an existing snapshot. This command requires the local sensitivity files, short checkpoint bundle, pilot data and Node with jsdom. For a downloaded copy, use the record replay below.

The [public release search](../output/verification/public_search_20261223.json) records the names and counts returned by the checked repositories. These searches can miss unindexed artifacts or software published under a different name.

The [session calculator](../output/budget/index.html#plan) works with a clean clone. The optional `scripts.runtime_budget` module also reconciles local session logs, which are excluded from Git. Where those logs are available, enter the fresh Colab balance, cap and desired reserve in compute units. For example, `python -m scripts.runtime_budget --balance 153 --cap 150 --reserve 6` uses the recorded session history and most recent rate. It takes the larger of the observed balance decrease and the time-based estimate. The calculation runs offline and cannot shut down a runtime.

## Replay the released measurements offline

Open the [comparison across schedules](../output/compare/index.html) to filter by table, figure or text claim. Several schedules share control observations. The small-batch columns for Tables 6 and 7 appear when each series has a complete test grid. The 1,929 entries consist of 1,465 table cells, 190 plotted points with 118 interval endpoints, and 156 text comparisons. Horizontal plot positions are stored alongside the vertical coordinates. The [full CSV](../output/compare/results.csv) separates the numeric match at printed precision from the status of the experiment. A match on the smaller sample does not establish a full replication.

For a CPU-only Colab replay, open [SelectPFN_Replay.ipynb](../SelectPFN_Replay.ipynb), choose a CPU runtime and run all cells. Supply the single matching `SelectPFN-records.zip` when prompted. This notebook already embeds the analysis code and reference ledgers. It verifies the records, rebuilds each comparison from case-level data, and offers the rebuilt tables, figures and an audit for download. Select a report and table or figure number in the fourth form. This verifies the independent analysis without training another network or running a baseline.

To keep the regenerated reports when running locally, pass `--tables-zip SelectPFN-recalculated.zip` to the command below and choose a new output name for each run. The archive contains only regenerated reports, diagnostic tables and the replay audit. A rounding match against the paper and a byte-identical replay of our own estimates are separate checks.

Keep the source archive and the separate records ZIP together. Extract the source archive into a new directory. Use the Python environment described above. Put the records ZIP in `output/SelectPFN-records.zip` or pass its location explicitly. From that directory, run

```sh
python -m scripts.replay_records --archive output/SelectPFN-records.zip
```

The replay checks the ZIP against [the release manifest](../output/verification/record_manifest.json), verifies every file digest and reads only numerical and metadata files. It rebuilds the estimates in an empty temporary directory and compares them with the supplied report. No model is fitted during replay. If an aggregate differs only in the last floating-point bits, the command reports the numerical difference and records that the files differ. All status labels and all published and displayed values must agree exactly. Replaying a record archive checks the reporting stage. Repeating the actual experiments requires the training and evaluation programs.

The individual case files and the supplementary diagnostic records are separate within the ZIP. A primary input directory and an optional comparison directory are selected by the manifest. Extra folders in the archive do not enter the primary report. Only trusted, verified run bundles should be used for training or checkpoint analysis.

The release manifest can also include secondary reports. The same replay command regenerates each listed report in a separate temporary directory. The [short-training report](../output/short/index.html) uses the same controls as the corresponding primary snapshot with independently tagged short checkpoints. A `reduced` result remains excluded from the full-schedule matches even when the complete evaluation dataset is available. The [replay summary](../output/verification/replayed_records.json) records equality independently for each set of seven files.

The 36,662-step model was trained using the full batch target. Its evaluation uses a separate directory because the checkpoint precedes the final update. The [repeat check](../output/verification/interim_recheck.csv) compares scores for all common cases with the earlier precision study. For an independent repeat on Apple Silicon use the restored `latest.pt` from the 36,662-step export. Set `CHECKPOINT` to that file and run

```sh
python scripts/fast_eval.py --checkpoint "$CHECKPOINT" --device mlx --precision bf16 \
  --study low,known,main,sweep,calibration --root runs/interim/step-36662/results --packed
python -m scripts.interim --root runs/interim/step-36662/results
python -m scripts.calibration_panel --root runs/interim/step-36662/results
python -m scripts.check_calibration_ties
python scripts/fast_eval.py --checkpoint "$CHECKPOINT" --device mlx --precision bf16 \
  --study response --root runs/interim/step-36662/results --packed
python -m scripts.intermediate_response --root runs/interim/step-36662/results
```

For Tables 8 and 17, the independent calculation groups equal scores before integrating the precision–recall curve. It also changes tie order and the number of equal-sized bins to measure their effect on calibration. The fixed-width bins used in the reliability plot have a different interpretation. Use `--report output/interim` with the same frozen inputs to compare the overall values, group estimates and plotted points against the report.

The [tie analysis](../output/verification/intermediate_calibration_ties.csv) is conditional on this checkpoint. Within one equal-score block, the positives on either side of a bin boundary follow a hypergeometric distribution under a uniform shuffle. Counts from distinct blocks can be combined exactly. The same block can span multiple bins, so the calculation does not multiply probabilities across bins. An [exhaustive check](../output/verification/intermediate_ties_check.json) verifies count limits and crossing probabilities on small samples.

The response check reconstructs each appended null column, checks which variables exceed probability 0.5, repeats the 64 subset draws and resamples whole prediction pairs for the intervals in Table 13. The first 118 TabPFN records have training fingerprints only. The other 232 also have test fingerprints. The following rerun retains the original reference values in the comparison and stores the repeated fits separately.

```sh
TAB_CHUNK_CELLS=60000 MLX_ENABLE_TF32=0 TAB_DEVICE=mlx TAB_METAL_PRECISION=fp32 TAB_ENSEMBLE=8 \
  python -m selectpfn.bench --study response --methods tab_all --limit 118 --root runs/tab-replay/results
python -m scripts.intermediate_response --report output/interim
```

The comparison uses the original MLX BF16 settings to test whether the recorded forward pass can be repeated. For another backend, run the evaluator with a separate destination and report it with `python -m selectpfn.report --root PATH --out output/other-backend`. Each timing includes that backend's overhead. A completed evaluation of an intermediate checkpoint cannot replace the final fit.

The [tree query check](../output/verification/tree_queries.json) repeats small BART and DART fits with the same training rows and seed, with zero or eight test rows. `python -m scripts.test_tree_fit` requires R and the BART package. The larger [recheck](../output/verification/panels/tree_replay.csv) compares every recorded measurement except elapsed time. Both use the corrected empty test input described in [the methods](../METHODOLOGY.md).

For a matched reanalysis of the GP baselines, `python scripts/gp_controls.py` reads the case-level GP files, independently verifies all seven non-neural Table 7 estimates from the primary comparison and writes [paired uncertainty intervals](../output/verification/gp_controls.csv). The optional `python scripts/gp_ard_sensitivity.py` and `python scripts/dart_sensitivity.py` repeat the fits under alternative optimization and tree-count settings. They retain the same 2,000 GP problems and separate their outputs under `results/sensitivity`.

## Evaluate the original batch schedule

In a working directory with the downloaded training states, `python -m scripts.final_panel --step 48067` verifies the nine intermediate evaluations without running inference. The 4,998 initial records include 720 main cases. The 7,200-case main grid incorporates these 720 cases, so this snapshot has 11,478 model evaluations. The same dataset can occur in several studies.

The final evaluation requires the verified GPU trials and the original 80,000-update checkpoint. After importing that checkpoint, keep the same MLX BF16 evaluator, 64 prediction draws, packing and case identifiers as the previous checkpoints. The following commands apply only to the local experiment directory with its data and weights.

```bash
python -m scripts.fast_eval --checkpoint runs/colab/main-0-paper-80000/paper/checkpoints/main-0/latest.pt \
  --root runs/trajectory/step-80000/results --study recommended --panel balanced \
  --precision bf16 --device mlx --packed --draws 64 --max-cells 60000 --minutes 125
python -m scripts.final_panel --extend 90
python -m scripts.final_panel --freeze
```

Repeat time-limited commands as needed. Extension starts with the main grid and preserves each original observation. Freezing requires all 7,200 main cases and the initial panel for the other eight studies. A partially extended study contributes only its complete initial panel until all additional replicates are present. The command prints the local study identifier for `scripts.refresh --export`. Intermediate training states and the reduced-batch continuation cannot populate this report.

To extend studies independently, use `python -m scripts.final_panel --extend 90 --studies main low` once the corresponding initial panels are complete. Each study has its own output files. Run only one writer at a time per study. For example, after `main` is complete, `--studies prediction --through-reps 10` covers the first 1,440 prediction cases. Then `--studies support_predict --through-reps 10` reuses those cases wherever the input, test rows, inference settings and weights agree. The number of draws stays at 64.

The [FP32 check on CPU](../output/verification/paper/progress.csv) tracks 48 low-dimensional cases at 23 checkpoints from step 744 through 80,000. The [training logs](../output/verification/paper/training.csv) and [curves](../output/verification/paper/progress.png) use all 1,166 reporting windows. This independent check is separate from the Table 3 results on 2,400 cases. Regenerate it with `python -m scripts.progression --root pilot/paper --model runs/colab/main-0-paper-80000/paper/checkpoints/main-0 --out output/verification/paper` after evaluating each checkpoint with `--study low --device cpu --precision fp32 --reps 1` under `pilot/paper/step-STEP`.

## Transfer several models to Colab

For the additional mixed-batch main run, use [SelectPFN_Continue.ipynb](../output/colab/SelectPFN_Continue.ipynb). Preview the schedule on CPU. To start at the exact 48,067-update state, use `output/colab/recover-main-0-paper-48067.zip` and leave the digest field blank. Its expected hash is embedded in the notebook. To restore a newer segment instead, supply `output/checkpoints/SelectPFN-continuation.zip` with the SHA-256 from the [transfer log](../output/verification/continuation-transfer.json). Do not spend units when a balance or rate is unavailable. The elapsed-time check includes the current kernel’s elapsed setup time and the number of minutes already connected before running its first cell. Retain complete exports and verify their digests before disconnecting. This model is deliberately incompatible with the ordinary `paper`, `compact` and `budget` profiles.

The adapted bundle is `output/checkpoints/SelectPFN-budget.zip`. Its [inventory](../output/verification/models-budget.json) gives the saved steps and distinguishes verified final weights from resumable optimizer states. A finished schedule needs only its model weights for evaluation. Model archives are separate from the code and measurement ZIPs.

The exploratory GP continuation uses `output/checkpoints/SelectPFN-compact-gp.zip` with the `compact` profile and model `gp`. See the [saved state](../output/verification/models-compact-gp.json) and [input verification for the 4,738-step kit](../output/verification/compact-gp-base-4738.json). The 25,000 and 100,000 milestones are targets. Only reached milestones with complete evaluations enter the comparison. This run keeps the original number of updates and uses smaller batches.

Run `python -m scripts.gp_series` from a clean clone to verify the initial GP state, including its training log, task counts and AdamW moments. This check uses the [packaged GP kit](../output/colab/compact/SelectPFN-GP-compact-4738.zip) and does not train a model. Run `python -m scripts.gp_colab_bridge` to build the separate G4, L4, T4 or A100 continuation kit from that state. Open the [compact GP notebook](../output/colab/compact-gpu/SelectPFN-GP-compact-4738.ipynb) in Colab and upload its matching ZIP from `output/colab/compact-gpu/`. Enter the displayed hourly rate and set a runtime allowance within the remaining project budget. In `restore` mode leave minutes at zero. Use `train` for a bounded segment and save each downloaded ZIP with its displayed SHA-256.

To check the multi-GPU launcher itself, run `python -m scripts.gp_series --kit output/colab/compact-gpu/SelectPFN-GP-compact-4738.zip`. The original and multi-GPU launchers have different outer digests. Both must contain the exact same initial training state.

For each export, append one `--segment FILE SHA256` pair to the verification command, in chronological order. Include the separate export at 25,000 steps. The verifier checks the log prefix, GPU, precision, first-stage weights and optimizer clock. Add `--destination runs/colab` to keep the latest verified state in its own directory, leaving the active experiment untouched. Reuse a verified export after a runtime interruption by running `python -m scripts.gp_colab_bridge --snapshot FILE --expected SHA256` to build the next kit.

The local `output/checkpoints/SelectPFN-short.zip` is a training bundle. Its [model inventory](../output/verification/models-short.json) lists the precise update of every saved run, configuration and checksum. The bundle stays separate from the source archive. To use it, open `SelectPFN_Studies.ipynb`, choose profile `short`, and select the required model names. Use the SHA-256 from the adjacent `.zip.sha256` file in `resume_sha256`, then select the ZIP when prompted. A partial checkpoint includes the optimizer. Finished models have their inference weights and the GP model retains both training stages once finished. The bundle excludes evaluations so that a new host can start its own consistent inference sequence. The first 1,250-step GP checkpoint corresponds to the short version of the 25,000-step row.

Create a new bundle from any compatible local run with

```sh
python scripts/bundle_models.py --work runs --profile short --models all \
  --out output/checkpoints/SelectPFN-short.zip --proof output/verification/models-short.json
```

The export code restores a fresh copy, checks the complete batch count and learning-rate history and validates all weight and optimizer tensors. For an additional cross-device check, `scripts/check_model_resume.py` can advance an incomplete model one step on CPU in a temporary directory. The [test record](../output/verification/resume-short.json) includes the exact archive SHA-256. Test updates are discarded.

## Precision, integration and resampling diagnostics

Use `python scripts/bart_bootstrap.py --root results` after completing the low-dimensional BART experiment and building the primary comparison. The [conditional bootstrap check](../output/verification/bart_bootstrap.json) quantifies the uncertainty in percentile endpoints estimated from 2,000 resamples.

The fixed step-21,543 diagnostic can be reproduced locally using the released checkpoint. Supply the actual path to `latest.pt` after a verified restoration. The paired panel is separate from the main result directory.

```sh
MLX_ENABLE_TF32=0 python scripts/precision_panel.py "$CHECKPOINT" --device mlx
python scripts/precision_audit.py output/verification/precision/main-0-21543-mlx \
  --cpu-rows pilot/paper/step-21543/low/main-0.jsonl
```

On an NVIDIA GPU use `--device cuda` and change the path suffix accordingly. The CPU reference rows are optional and require the same parameters and case hashes. The [paired precision results](../output/verification/precision/main-0-21543-mlx/summary.csv) and [PR integration comparison](../output/verification/precision/main-0-21543-mlx/integration.csv) describe the paired panels. Mean AP, trapezoidal area and expected AP under random tie breaking are reported separately.
