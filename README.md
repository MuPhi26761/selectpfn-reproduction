# SelectPFN — independent reproduction (arXiv:2610.21950)

[SelectPFN](https://arxiv.org/abs/2610.21950v1) is a neural network that selects useful columns in a table and uses them to predict an outcome for new rows. I [implemented the model](selectpfn/model.py#L165) in PyTorch, [trained it from scratch](selectpfn/train.py#L307) and compared it with other methods on simulated and real data.

My **prototype** (Reduced) used 4,000 steps, a target of 16,000 input cells per batch and 24,332 simulated training tasks. I trained the standard model (Full) at the paper’s scale with the same architecture, 80,000 steps, a target of 350,000 input cells per batch and 10,320,375 tasks.

**On the main test, my prototype ranked variables better on average than all 12 baselines with complete results, but rarely selected the exact set.**

## 1. Key results

A higher area under the precision–recall curve (AUPRC) means better ranking.
I compared both models on the same independently generated datasets.

| Experiment (paper table) | Metric | Paper | This repo | Test cases | Scale |
|---|---|---:|---:|---:|---|
| Prototype (1) | AUPRC | 0.754 | **0.612** | 7,200 | Reduced |
| Standard model (1) | AUPRC | 0.754 | **0.797** | 7,200 | Full |
| Prototype (1) | Exact recovery | 0.192 | 0.008 | 7,200 | Reduced |
| Standard model (1) | Exact recovery | 0.192 | 0.245 | 7,200 | Full |
| 20 predictors (3) | AUPRC | 0.916 | 0.933 | 2,400 | Full |
| Exact posterior (7) | Mean absolute probability error | 0.047 | 0.150 | 2,000 | Reduced |
| Calibration (8) | Expected calibration error × 1,000 | 0.500 | 0.673 | 10,000 | Full |
| Simulation (9) | RMSE / TabPFN | 0.946 | 0.951 | 2,160 of 7,200 | Full |
| Knockoff+, 20 active (10) | Power at a 0.200 false discovery target | 0.640 | 0.253 | 1,600 | Reduced |
| OpenML, simulated (12) | AUPRC | 0.517 | 0.566 | 1,400 | Full |
| OpenML, observed (13) | RMSE / TabPFN | 1.325 | 1.227 | 350 | Full |

- **Replicated** · In both studies, the standard model had lower prediction error than TabPFN on simulations and higher error on observed OpenML responses.
- **Different** · Design D accounts for about three quarters of the standard model’s AUPRC gap. With 20 active variables and exact knockoffs, I found lower power than Lasso.
- **Untested** · I could not measure variation across seeds at the paper’s scale or finish every TabPFN comparison.

## 2. Figures

### 1 · The prototype often leaves useful variables out

I selected variables with inclusion probability above 0.500. In 7,200 tests, the prototype found the exact set 60 times and the standard model 1,762 times.

![On 7,200 datasets the prototype finds 0.347 of useful variables, versus 0.612 in the paper and 0.670 for my standard model.](docs/figures/01-prototype.png)

### 2 · The prototype trails LinearPFN with 20 predictors

Against LinearPFN on 2,400 paired tests, the AUPRC gains were +0.050 (paper), +0.050 (Full) and −0.050 (Reduced).

![All twelve main comparisons favor SelectPFN. LinearPFN ranks ahead of the prototype on the smaller predictor set.](docs/figures/02-advantages.png)

### 3 · The gap narrows without D

A separate network generates responses in D.
Across the other 5,400 cases, I estimate 0.779 AUPRC from the paper’s plot versus 0.793 (Full). I could not determine the cause of the residual gap.

![The difference on D exceeds the differences on A–C for SelectPFN, Lasso, DART and HSIC-Lasso.](docs/figures/03-designs.png)

### 4 · The gain from interaction training is smaller here

I varied the share ω of training tasks with pure interactions and counted detections separately for each variable.
I show the Full model separately. It used a different mix and twice as many steps.

![Detection at the two extreme weights improves less in my Reduced runs than in the paper. The later one-percent evaluation appears on the second row.](docs/figures/04-interactions.png)

### 5 · TabPFN predicts observed responses better

A root mean squared error (RMSE) ratio below 1 favors SelectPFN.

![The paper and my Full model favor SelectPFN on simulated data and TabPFN on observed OpenML responses.](docs/figures/05-prediction.png)

## 3. Experiments reproduced

**Full** matches the paper’s scale for that method. **Reduced** uses fewer steps, smaller batches or fewer estimators.
**Not run** marks a missing test. Counts show coverage separately and can overlap.

### Training

| Run | Paper protocol | My protocol | Scale |
|---|---|---|---|
| Standard, seed 0 | 80,000 steps, 300,000–400,000 cells per batch | 80,000 steps, target 350,000 cells, 10,320,375 tasks | Full |
| Standard training time | 4.9 GPU-hours on RTX 4090 | 17.6 GPU-hours across A100, T4 and L4 sessions | Full |
| Other networks shown here | Model-specific schedules | 16,000 cells per batch (target) | Reduced |

### Tests

| Experiment | Paper protocol | My protocol | Scale |
|---|---|---|---|
| Main selection (1, 2, 15, 16) | 7,200 datasets | 7,200 with 12 paired baselines | Full |
| Prototype (seed 0) and repeats (1, 11) | Seeds 0–2 | 4,000 steps and 7,200 main tests per seed | Reduced |
| SelectPFN-L (1, 2, 15) | 120,000 steps | 6,000 steps, 7,200 main tests | Reduced |
| TabPFN permutation (1, 15) | 8 estimators | 48 of 1,440, restricted to 50 predictors | Full |
| Permutation check (1, 15) | 8 estimators | 144 of 1,440 with 1 estimator | Reduced |
| Low dimension (3, 20) | 20 predictors | 2,400 tests with 3 paired baselines | Full |
| TabPFN SHAP (3, 20) | 8 estimators | 48 of 960 with 8 estimators | Full |
| Joint Holm tests (2, 15, 20) | All paired comparisons | Bounds only | Not run |
| Exact recovery (4, 18) | 6 designs | 9,720 tests | Full |
| Training mixture (5) | Remove pure interactions and weak effects, add main effects | 4,000 steps, 7,200 main tests | Reduced |
| Standard interactions (6) | 30 settings | 3,000 tests | Full |
| Interaction weights (6) | 9 runs at 40,000 steps | All 9 tested at 2,000 steps. At 40,000, 7 trained and 3 tested. | Reduced |
| Gaussian process posterior (7) | Exact probabilities, 25,000 steps | 25,000 steps, 2,000 tasks | Reduced |
| Posterior variants (7) | Standard and large networks | 1,250 and 5,000 steps for standard, 4,000 for large. Same 2,000 tasks. | Reduced |
| Later posterior test (7) | 100,000 steps | Last saved step 93,584 | Not run |
| Posterior checks (7, Appendix B.3) | Exact enumeration, GP-ARD and DART | Same 2,000 tasks | Full |
| Calibration (8, 17) | 10 of 10 groups within ±0.050 | 10 of 10 on 10,000 tasks | Full |
| Prediction (9) | Average over 64 subsets | 7,200 predictions, 2,160 of 7,200 paired | Full |
| Knockoff+ (10) | 50,000–60,000 steps | 3,000 steps, 4,800 tests per construction | Reduced |
| Knockoff baselines (10) | Lasso and random forest | Same 4,800 tests per construction | Full |
| Swap test (Appendix B.4) | Exchange variables with their knockoffs | 20 checks on the same network | Reduced |
| OpenML selection (12) | Simulated responses | 1,400 datasets | Full |
| OpenML prediction (13) | Observed responses | 350 splits | Full |
| Generator audit (14, Appendix B.5) | Check variable labels | 114,000 tasks | Full |
| Prediction by design (19) | Error relative to noise | 9,720 recovery cases | Full |
| Bayesian example (paper Figure 6) | Vary interaction frequency | 7 weights on 2,100 datasets | Full |

I tested each interaction weight in Table 6 on the same 3,000 datasets. I included the [later result at ω = 0.010](analysis/gaps/interactions.csv).

## 4. Discrepancies

### 4.1 · Design D changes the headline score

**Observation** · On 1,800 cases, AUPRC was 0.680 in the paper and 0.810 here.<br>
**Evidence** · Holding SelectPFN fixed on 72 cases, I measured 0.807 with my generator and 0.702 on average across 64 alternatives.<br>
**Most plausible cause** · My draw may make the task easier. I could not recover the author’s generator weights.<br>
**What would settle it** · Retest with the author’s generator.

![Only two alternative response networks gave higher AUPRC than my original draw with SelectPFN held fixed.](docs/figures/06-generator.png)

### 4.2 · Well-ranked interactions can fall below the cutoff

**Observation** · Detection was 1.000 (paper) versus 0.210 (Reduced) on 100 tests at ω = 0.300, 1,000 rows and signal-to-noise ratio 20.<br>
**Evidence** · Of 158 misses, 130 ranked in the top six but failed the probability cutoff.<br>
**Most plausible cause** · Smaller batches exposed the model to fewer examples, which may have limited learning.<br>
**What would settle it** · Vary batch size alone at fixed ω.

### 4.3 · Knockoff power falls below Lasso’s

**Observation** · At a false discovery rate target of 0.200 on 1,600 tests with 20 active variables, power was 0.640 (paper) versus 0.253 (Reduced).<br>
**Evidence** · Lasso scored 0.470 and 0.477 respectively. My network selected nothing on 568 tests.<br>
**Most plausible cause** · Shorter training may have limited detection.<br>
**What would settle it** · Compare both schedules with identical knockoff copies.

### 4.4 · Posterior error stays higher

**Observation** · Mean absolute error was 0.047 (paper) versus 0.150 (Reduced) on 2,000 tasks.<br>
**Evidence** · Of 823 disagreements with exact Bayesian selection, 515 involved omissions alone.<br>
**Most plausible cause** · I could not determine the cause. Batch size is one possibility.<br>
**What would settle it** · Hold training length fixed, vary batch size and compare on identical tasks.

### 4.5 · Baseline implementation matters

**Observation** · Group-MCP’s AUPRC was 0.766 (paper) versus 0.520 (Full) on 2,400 datasets with 20 predictors.<br>
**Evidence** · Changing the architecture and optimizer on 48 fixed cases shifted AUPRC from 0.517 to 0.412.<br>
**Most plausible cause** · My settings may differ from the author’s.<br>
**What would settle it** · Run both implementations on identical splits.

## 5. Repository map

To check the code without training, start at the repository root in a virtual environment with Python 3.11 or later. After installation, both checks run offline on a CPU.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/test_model.py tests/test_gap_analysis.py
python -m scripts.gap_analysis --out tmp/gap-replay
```

In `tmp/gap-replay/integration.csv`, filter on `designs=ABCD`. The `exact_cases` column should show 60 for `prototype` and 1,762 for `main`.

- [selectpfn/](selectpfn/) · PyTorch model, data generators, training and evaluation. I explain the design in [METHODOLOGY.md](METHODOLOGY.md).
- [tests/](tests/) · Checks for the model, simulations and reported statistics.
- [scripts/](scripts/) · Tools to run experiments, compare results and redraw the figures.
- [reference/](reference/) · Paper source archive and values I extracted from the tables and plots.
- [output/](output/) · [Measurements](output/compare/results.csv), verification reports and [results summary](output/BILAN.md). I list the completed runs in [CHECKPOINT.md](CHECKPOINT.md).
- [analysis/](analysis/) · Data behind the [discrepancy checks](analysis/gaps/README.md) I discuss in [EXPERIENCES.md](EXPERIENCES.md).
- [docs/](docs/) · [Reproduction guide](docs/REPRODUCTION_LOG.md), [Colab notebooks](docs/notebooks/), figures and technical notes.
