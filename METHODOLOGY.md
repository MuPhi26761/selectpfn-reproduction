# SelectPFN implementation

I implemented the two passes of SelectPFN in PyTorch.
The first assigns a probability to each predictor. The second predicts a response using a chosen subset of predictors.
Both passes use the same transformer weights.

## From a table to a prediction

Consider one simulation with 100 observed rows and 50 predictors.
I know which columns generated the response because I chose them when I simulated the data.
I keep that information separate from the observations the model receives.

1. I pass the 100 labelled rows to the [selection head](selectpfn/model.py#L221).
   It returns 50 scores. A sigmoid converts each score to an inclusion probability.
2. I use those probabilities to rank the columns. For a single selected set, I keep columns with probability strictly above 0.500.
3. For prediction, I draw 64 subsets. In each draw I sample columns independently using their inclusion probabilities.
   Every test row uses the same subset for that draw.
4. I [gather the chosen columns](selectpfn/model.py#L152) before the second pass.
   A missing-response embedding marks the test rows. The model returns a distribution for each response.
5. I [average the distributions](selectpfn/inference.py#L210) and take the mean for a point prediction.
   If a subset appears several times, I evaluate it once and give it the corresponding weight.

I also run the prediction pass with the single selected set and with the true active columns.
The latter is the oracle comparison. It lets me check how well the prediction head works when it receives the right inputs.

## Training tasks

At each update I generate a batch of regression tasks.
Each task has a set of active columns, a response function and noise.

My [implementation of Table 14](selectpfn/prior.py) draws from seven families of response functions.
The standard schedule raises the maximum number of predictors from 50 to 200 and then 500.
I sample independent, autoregressive, block-correlated and factor-based inputs.

For each task I split the rows into observed and query rows.
I standardize the response using the observed rows.
The selection loss is binary cross-entropy over predictors.
The prediction loss is the negative log-likelihood of the query responses.
I average each loss within the task and add the two terms.

The prediction head first sees the true set or a version with columns added or removed.
After the first 10% of training, I sample the true set 40% of the time, a perturbed set 30% of the time
and a set drawn from the model’s own probabilities 30% of the time.
This exposes the prediction head to selection errors.

## Network and optimizer

The standard network uses six layers, four attention heads and a width of 128.
Within a row, attention connects features to one another and to the response.
Within a column, only observed rows provide keys and values.
The selection head pools across rows. The prediction head reads the response cell of each query row.

I represent the predictive density with 254 equal-width bins between −3.5 and 3.5
and a half-normal tail at either end. I chose a tail scale of 0.5 in standardized units.

I use AdamW with a peak learning rate of 0.0003, a 2% warmup and cosine decay.
When memory is limited, I split a batch into smaller groups of whole tasks.
I weight each group’s gradient by its share of tasks before taking one optimizer step.
This lets me keep the same number of tasks per update across devices.

## Paired data and seeds

I generate benchmark data separately from the training tasks.
For each simulation I use the design, row count, predictor count, correlation, signal-to-noise ratio and repetition to set the seed.
Each method sees the same observations and active columns within a comparison.
I check the held-out rows as well when comparing predictions.

I set aside 256 test rows for the main simulations.
The noise scale comes from the signal variation in the training rows.
In design D, I use a separate neural network to generate responses.
I fixed this network at seed 0 before scoring the models.

## Scoring

| Measure | Calculation |
|---|---|
| AUPRC | I compute average precision per dataset, grouping tied scores, then average across datasets. |
| Exact recovery | I count a success only if the selected set equals the active set. |
| False discovery proportion | I divide the number of irrelevant selections by the number selected. An empty set scores zero. |
| Prediction error | I take the square root of the mean squared error over held-out rows. |
| Calibration | I compare the mean probability in a bin with the fraction of active variables in that bin. |

For a paired ranking comparison, I subtract the baseline’s AUPRC on each dataset before averaging.
For Table 9, I average errors within each setting, divide the two means and take the geometric mean across settings.
I use 2,000 bootstrap samples and keep paired observations together.

## Implementation notes

The [technical appendix](docs/technical/methodology.md) gives the distributions, baseline settings and numerical checks.
The [worked examples](docs/technical/theory.md) cover the loss, selection threshold and knockoff signs.
The [experiment guide](EXPERIENCES.md) explains how I interpret the comparisons.

## AI use

I used OpenAI Codex to help implement the methods, run experiments, check results, investigate discrepancies and write the documentation.
