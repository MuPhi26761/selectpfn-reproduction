# SelectPFN experiments

I used the same test data for the prototype and the standard model.
My largest improvement over the prototype was on design C. My largest difference from the paper was on design D.

## Ranking and selection

The prototype sometimes puts every useful variable ahead of every irrelevant one and still misses the correct set.
A true variable can rank high while its inclusion probability stays below the cutoff.

I counted these cases on the 7,200 datasets in Table 1.

| Outcome | Prototype · Reduced | Standard · Full |
|---|---:|---:|
| All active variables ranked above all inactive ones | 444 | 2,453 |
| Of these, exact selection | 60 | 1,762 |
| Of these, only omissions | 374 | 398 |
| Of these, only extra variables | 10 | 293 |

The prototype missed the exact set despite a perfect ranking in 384 cases. Of these, 374 were omissions.
In all other failures, at least one inactive variable ranked as high as an active one.
Changing the cutoff alone could never recover the exact set on those datasets.

The [ranking counts](analysis/gaps/integration.csv) also let me check a scoring choice.
With linear interpolation of the precision–recall curve, the standard model scores 0.791 instead of 0.797.
Both exceed the paper’s 0.754 on the main test.

## Effects of training scale and design

I trained the prototype on 24,332 tasks and the standard model on 10,320,375.
Both use the same architecture. Each design contributes a quarter of the overall score.

| Design in Table 16 | Paper AUPRC | Prototype · Reduced | Standard · Full | Test cases |
|---|---:|---:|---:|---:|
| A | 0.890 | 0.737 | 0.893 | 1,800 |
| B | 0.840 | 0.729 | 0.850 | 1,800 |
| C | 0.610 | 0.355 | 0.636 | 1,800 |
| D | 0.680 | 0.628 | 0.810 | 1,800 |

I padded the paper’s two-decimal scores with a final zero.
In the [paired comparison](analysis/gaps/training.csv), the average gain from Reduced to Full is 0.185 across A–D and 0.186 across A–C.
Removing D barely changes this contrast.

### Design D

In D, a neural network generates the response. A different network, SelectPFN, estimates which variables matter.
I held SelectPFN, the predictors and the standardized noise fixed, then changed the response network.

The effect also appears in exact recovery.
On 36 datasets with 800 rows, the original generator gave 24 exact selections, a rate of 0.667.
I averaged 0.264 across 64 [alternative generators](output/verification/panels/design_D_recovery.csv) on those same cases.
I kept the original draw for the main comparisons.

### Exact recovery at 800 rows

Table 4 reports a subset of Table 18. Each row below uses 540 datasets at 800 observations per dataset.

| Design | Paper exact recovery | Prototype · Reduced | Standard · Full |
|---|---:|---:|---:|
| C, including an interaction | 0.240 | 0.000 | 0.309 |
| D, neural response | 0.230 | 0.011 | 0.617 |
| L10, ten linear effects | 0.530 | 0.004 | 0.524 |

On C, my standard model recovered both interaction variables 191 times.
It recovered the entire set 167 times.
The [full breakdown](output/verification/panels/standard_support.csv) includes six designs at three sample sizes.

## Training variants

For the Table 5 ablation I removed the pure interaction family and the weak-effect regime.
I also reweighted the other families and kept main effects in the pairwise tasks.
On 1,800 design C datasets, AUPRC fell from 0.355 to 0.307 in my Reduced runs.
The corresponding paper values are 0.609 and 0.503.

In Table 6, I varied the probability of drawing a pure interaction task while keeping the relative frequencies of the other families fixed.
I counted detections of the two target variables separately.
The setting below uses 800 rows and a signal-to-noise ratio of 5.

| Training mixture | Paper detection rate | This repo | Datasets | Scale |
|---|---:|---:|---:|---|
| 0% pure interactions | 0.010 | 0.005 | 100 | Reduced |
| 1% pure interactions | 0.040 | 0.000 | 100 | Reduced |
| 30% pure interactions | 0.890 | 0.100 | 100 | Reduced |
| Standard model | 0.970 | 0.955 | 100 | Full |

The 30% run detected 20 of the 200 targets.
The standard model detected both variables on 94 datasets and one variable on another three.
The [detection rates](analysis/gaps/interactions.csv) count both decisions in each dataset.

## Probability checks

For Table 7, I enumerated all subsets in a small Gaussian process model.
That provides a reference inclusion probability for each variable.
For Table 8, I compared mean probabilities with the observed frequency of active variables in each group.

| Test | Paper | This repo | Tasks | Scale |
|---|---:|---:|---:|---|
| Exact agreement with the Bayesian selection, Table 7 | 0.780 | 0.589 | 2,000 | Reduced |
| Groups within 0.050 of observed frequency, Tables 8 and 17 | 10 of 10 | 10 of 10 | 10,000 | Full |

The two tests use different networks and task distributions.
A group can be well calibrated even when the model selects the wrong variables on individual tasks.

## Prediction with known and observed responses

In Table 9, I compared the prediction from the selected set with the prediction from the true set.
The RMSE ratio was 1.089 on 7,200 datasets, close to the paper’s 1.087.
Both predictions use the same fitted network.

For Table 19, I compared my two training schedules on 9,720 datasets.
The Full model’s RMSE divided by the prototype’s was 0.777 when averaging over subsets.
With the true columns supplied to both models, the [ratio](output/verification/panels/support_prediction_training.csv) was 0.802.
The prediction error fell even when neither model had to select columns.

In Table 12 I generated responses on real predictors, so I knew the active variables.
In Table 13 I used the observed responses to compare prediction errors.
Tecator accounted for 50 of 350 splits. Removing it in a [sensitivity check](analysis/gaps/real_prediction.csv) lowered the Full model’s RMSE ratio to TabPFN from 1.227 to 1.068.
TabPFN still had the lower error.

## Limitations

- I could not recover the author’s simulation seeds or the fixed weights for D.
  My generator check shows that the draw matters. I could not determine the cause of the remaining difference on A–C.
- I ran one standard training seed at Full scale. The prototype differs in batch size, number of updates and hardware.
  I cannot attribute the difference to any one of these changes.
- I implemented Group-MCP and the sparse Bayesian network from published descriptions.
  Their tuning choices can affect the comparisons.
- Some TabPFN tests cover a subset of the planned cases. I could only bound the joint Holm adjustments for the main and low-dimensional comparisons.

The [coverage table](CHECKPOINT.md) lists the available tests.
The [numerical sources](docs/NUMBERS.md) identify the rows behind the README figures.
