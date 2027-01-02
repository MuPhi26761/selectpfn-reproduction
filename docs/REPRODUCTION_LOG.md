# Running the reproduction

## Replay the released measurements offline

I included the counts, ranks and probabilities used in the [discrepancy analysis](../analysis/gaps/README.md).
You can check the model’s behaviour and rebuild the analysis on a CPU without a training run, a checkpoint or a Colab account.

Start in the repository root with an active Python 3.11 or newer environment.
I used Python 3.12. The first command installs dependencies. The next two work offline.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/test_model.py tests/test_gap_analysis.py
python -m scripts.gap_analysis --out tmp/gap-replay
```

The tests check, among other things, that changing a discarded column leaves the prediction unchanged.
The last command writes 17 CSV files to `tmp/gap-replay/` and leaves the original measurements in place.
To check the main result, open `integration.csv` and look for the two rows with `designs=ABCD` and `study=prototype` or `study=main`.
The `exact_cases` counts should be 60 and 1,762.

## Finding a published comparison

I collected the paper values and the measurements in [results.csv](../output/compare/results.csv).
Filter on `section`, `row`, `metric` and `statistic`.
For the main ranking result, use `Table 1`, `main-0`, `auprc` and `estimate`.

| Column | Meaning |
|---|---|
| `published` | Value printed in the paper |
| `original_value` | Standard model at Full scale or a comparison method |
| `expanded_value` | Result on the larger test grid, including the Reduced prototype |
| `compact_gp_value` | Gaussian process model with a smaller training batch |
| `compact_omega_value` | Interaction runs with smaller batches in the original comparison |

For each prefix, `_n` counts available test cases and `_expected` gives the target.
An empty value means there is no estimate in that column.
The [source index](NUMBERS.md) maps the README to the underlying data.
Run `python scripts/readme_figures.py` to redraw the six PNG files in `docs/figures/`. This replaces the existing images.

## Colab notebooks

I kept two starting points. Both include the code used when I built them.
For the current implementation, use [the Python package](../selectpfn/) directly.

| Notebook | Purpose and default behaviour |
|---|---|
| [Budget](notebooks/SelectPFN_Budget.ipynb) | Preview the Reduced schedule on a CPU. Leave `dry_run` enabled to inspect commands without training. |
| [Colab](notebooks/SelectPFN_Colab.ipynb) | Run a 12-step software check, including training and prediction. It defaults to a GPU runtime. |

The check uses a two-layer model. Its scores do not enter the paper comparison.
To inspect the prototype in Budget, set `models` to `main-0` and `profile` to `budget`.
The `panel` setting controls the number of test cases. The `paper` panel retains the Reduced training schedule.

## Local run plans

I use the command line to inspect each stage before allocating resources.
These examples print the commands for training the prototype and evaluating an existing Full model.

```sh
python -m selectpfn.plan --profile budget --stage train --run main-0 --dry-run
python -m selectpfn.plan --profile paper --stage evaluate --run main-0 --study main --dry-run
```

Removing `--dry-run` starts the requested stage.
The evaluation expects the matching model under `runs/paper/checkpoints/main-0/`.
I kept trained weights and optimizer states outside Git.

For optional baselines, see the [Python versions](environment/requirements-lock.txt) and [R environment](environment/r-environment.yml).
The R baselines use `Rscript`. Some numerical checks use a C++17 compiler and BLAS/LAPACK.
OpenML data and third-party model weights are separate downloads.

## Case-level replay

The full replay requires a separate `SelectPFN-records.zip` matching the [record manifest](../output/verification/record_manifest.json).
The ZIP is absent from this repository. The public check above uses only the smaller files included in Git.

With a matching archive, run the following command from the repository root.

```sh
python -m scripts.replay_records --archive output/SelectPFN-records.zip
```

This rebuilds reports in a temporary directory and compares them with the saved tables.
I kept the [recorded replay check](../output/verification/replayed_records.json) alongside the measurements.

## Archived notebooks

I kept these notebooks for readers tracing a specific run.
Some start work immediately when executed. The submitted copies preserve earlier code and settings.

| Notebook | Purpose |
|---|---|
| [Replay](notebooks/archive/SelectPFN_Replay.ipynb) | Rebuild the reports on a CPU from the matching records ZIP. |
| [GP](notebooks/archive/SelectPFN_GP.ipynb) | Preview the two-stage Gaussian process experiment in Table 7. |
| [Studies](notebooks/archive/SelectPFN_Studies.ipynb) | Run the earlier multi-model schedule. Running all cells starts training. |
| [Submitted Budget](../output/colab/SelectPFN_Budget.submitted.ipynb) | Inspect the Reduced run settings submitted to Colab. |
| [Submitted Colab](../output/colab/SelectPFN_Colab.submitted.ipynb) | Inspect the single-model notebook submitted to Colab. |
| [Submitted Studies](../output/colab/SelectPFN_Studies.submitted.ipynb) | Inspect the submitted multi-model configuration. |
| [Budget reports](../output/colab/reports/SelectPFN_Budget.ipynb) | Inspect the version used to check reporting on the smaller test panel. |
| [Continue](../output/colab/SelectPFN_Continue.ipynb) | Trace a separate run that switched to smaller batches after step 48,067. |
| [A100](../output/colab/a100/SelectPFN_A100.ipynb) | Inspect the A100 timing checks at the same checkpoint. |
| [GPU](../output/colab/gpu/SelectPFN_GPU.ipynb) | Inspect the continuation of the standard schedule across GPU types. |
| [GP transfer](../output/colab/compact-gpu/SelectPFN-GP-compact-4738.ipynb) | Trace the transfer of the smaller-batch Gaussian process run. |
| [Interaction weights](../output/colab/omega/SelectPFN-omega-L4-30ba695c1062.ipynb) | Inspect the Table 6 training setup for the L4. |
