# Training and test coverage

I count training runs and evaluations separately.
A run ends when the model reaches its target step. I can then evaluate the same weights on several tests.

## Completed evaluations

| Weights | Completed tests | Case evaluations | Scale |
|---|---:|---:|---|
| [Standard model](output/report/jobs.csv), seed 0 | 9 of 9 | 50,990 | Full |
| [17 networks on the initial test sets](output/budget/report/panel_summary.json) | 44 of 44 | 28,936 | Reduced |
| [The same networks at the paper’s test counts](output/extended/jobs.csv) | 42 of 44 | 209,840 | Reduced |

The two missing tests are SelectPFN-L predictions for Tables 9 and 19.
For the other 42 tests, the larger sets include the initial cases.
I used the same weights throughout the expansion.

A case evaluation is one use of a model on one test case.
For instance, I used the same 7,200 datasets for selection and prediction in Tables 1 and 9.
The [overlap table](output/verification/standard_overlap.csv) shows which tests share inputs.

## Training runs

Only the [standard model](output/verification/colab-main-0-paper-80000.json) reached 80,000 steps with a target of 350,000 cells per batch.
All 17 networks in the [Reduced schedule](output/budget/training.csv) reached their targets, totalling 52,000 steps.
I kept the same 16,000-cell target for two longer Reduced studies.

### Interaction weights

At each weight I used the same 3,000 test cases.
The [model records](output/verification/verified_models.csv) give the last saved step for each run.
The last column identifies the runs I evaluated at 40,000 steps.

| Pure interaction share | Seed 0 steps | Seed 1 steps | Models evaluated |
|---|---:|---:|---|
| 0% | 40,000 | — | Seed 0 |
| 1% | 40,000 | 40,000 | Seed 0 |
| 3% | 29,538 | 40,000 | Not run |
| 12% | 39,092 | 40,000 | Not run |
| 30% | 40,000 | 40,000 | Seed 0 |

I used one seed at 0% by design. The [original comparison](output/omega-compact/omega_conditions.csv) covers 0% and 30%.
The [later analysis](analysis/gaps/interactions.csv) includes the 1% run.

### Gaussian process posterior

I evaluated the 25,000-step checkpoint on 2,000 tasks.
The last saved step was 93,584 of 100,000. I have no result for the final checkpoint.
In the [expanded tests](output/extended/jobs.csv#L43-L45), `gp-100k` names the corresponding paper row.
The `observed_step` column shows that this shorter run used 5,000 steps.

## TabPFN coverage

| TabPFN comparison | Test cases | Scale |
|---|---:|---|
| [Permutation with eight estimators](output/verification/panels/permutation_ensemble.csv), 50 predictors | 48 of 1,440 | Full |
| [Permutation with one estimator](output/verification/panels/importance_pairs.csv#L7) | 144 of 1,440 | Reduced |
| [SHAP with eight estimators](output/verification/panels/importance_pairs.csv#L17) | 48 of 960 | Full |
| [Prediction on simulations](output/verification/panels/table9_estimates.csv#L17) | 2,160 of 7,200 | Full |

The 48 eight-estimator permutation cases are a subset of the 144 one-estimator cases.
The prediction comparison covers 15 repetitions of all 144 settings.
The [earlier report on 720 cases](output/verification/prediction-720/README.md) covers the first five repetitions.
The [Holm bounds](output/verification/holm-80000/README.md) use the available paired tests.

## Detailed results

I kept separate reports for [main selection](output/verification/main-80000/README.md),
[20 predictors](output/verification/low-80000/README.md), [interactions](output/verification/sweep-80000/README.md)
and [OpenML](output/verification/openml-80000/README.md).
The [verification report](output/verification/REPRODUCTION.md) checks agreement at the paper’s printed precision.
