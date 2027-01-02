"""Build the cost-limited, nested-panel Colab entry point with no dependency on a repository."""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nb

from scripts.build_notebook import payload

TARGET = Path("docs/notebooks/SelectPFN_Budget.ipynb")

INTRO = """# SelectPFN · training on a limited Colab budget
**Independent study of [Bin Luo, arXiv 2610.21950v1](https://arxiv.org/abs/2610.21950v1)**

The default preview prints the run order on CPU. It starts no training. For a live segment, check Colab’s displayed units per hour, set the allowance for **this runtime**, uncheck **dry_run** and run all cells. After a segment, download its ZIP and release the runtime in the Runtime menu. An allocated GPU can keep using units while idle.

The **budget** schedule keeps all 17 architectures and initial seeds, the priors, curriculum, original range of table sizes and the two-stage GP experiment. It runs one twentieth of the updates with a target of 16,000 input cells per update. The smaller batch and shorter schedule can materially change the results. **Paper** uses the original 350,000-cell target and all updates. **Short** also caps training shapes for the earlier pilot. **Check** tests the code on CPU.
"""

OPTIONS = """#@title 1 · Choose the experiment and time allowance
profile = "budget" #@param ["budget","short","paper","check"]
panel = "balanced" #@param ["core","balanced","paper"]
models = "all" #@param {type:"string"}
stage = "pipeline" #@param ["pipeline","train","ranking","prediction","evaluate","all","baselines","controls","numerics","report"]
studies = "auto" #@param {type:"string"}
control_methods = "auto" #@param {type:"string"}
control_jobs = 1 #@param {type:"integer"}
permutation_estimators = 1 #@param [1,8]
shap_estimators = 8 #@param [1,8]
dry_run = True #@param {type:"boolean"}
session_minutes = 45 #@param {type:"integer"}
units_for_this_runtime = 1.5 #@param {type:"number"}
displayed_units_per_hour = 1.32 #@param {type:"number"}
already_connected_minutes = 2 #@param {type:"number"}
reserve_minutes = 8 #@param {type:"number"}
resume_sha256 = "" #@param {type:"string"}
download_snapshot = True #@param {type:"boolean"}
save_to_drive = False #@param {type:"boolean"}
import time
if "budget_clock" not in globals():
    budget_clock = time.monotonic()
workers, cpu_controls, eval_precision = 2, "", "auto"
automatic_gpu_memory, training_microbatch_cells = True, 147000
fast_draws, max_prediction_cells = True, 144000
"""

GUIDE = """### Keeping comparisons fair

The full model study has 226,760 evaluation records across 44 jobs. The **balanced** panel has 28,936 and the **core** panel has 7,020. All panels keep every design setting, both knockoff constructions and 64 subset draws for prediction. The first numbered replicates of each setting are shared. Numbered GP and calibration tasks use a fixed prefix. The same inputs are paired across methods. Training is unchanged when only **panel** changes.

| Study | Core | Balanced | Paper |
|---|---:|---:|---:|
| Main and low, replicates per setting | 1 | 5 | 50 |
| Support, replicates per setting | 1 | 5 | 30 |
| Interaction, replicates per setting | 5 | 20 | 100 |
| Known support, real predictors | 1 | 5 | 25 |
| Real responses | 2 | 10 | 50 |
| Prediction, main / support | 1 / 1 | 1 / 1 | 50 / 30 |
| Knockoffs per setting and construction | 5 | 20 | 200 |
| Sign swaps | 20 | 20 | 20 |
| GP tasks per checkpoint | 100 | 500 | 2,000 |
| Calibration tasks per model | 200 | 1,000 | 10,000 |

Use **models** to select a comma-separated list such as **main-0,gp,knockoff**. **Pipeline** alternates training and evaluation at every checkpoint. The GP milestones are 1,250 and 5,000 updates on the reduced schedules. To expand a panel, keep the same profile and device precision and run **evaluate** with the larger panel. Existing records are retained. A smaller panel will never remove previous observations.

### Comparisons and tables

Use **baselines** to fit a comparison group. For example, set **studies** to **main** and **control_methods** to **lasso,enet,scad,mcp**. The menu printed below lists valid names. **Controls** runs the two knockoff baselines. **Numerics** with **studies** set to **gp,gpard,dart,meta** provides the reference panels for GP and calibration. Other numerical checks retain the paper counts. Installations for selected methods run in live mode only. Prefer CPU runtimes for conventional regression and numerical checks. Use GPU time for neural methods.

The reduced panels use one repetition per design setting for the TabPFN permutation and SHAP comparisons. Estimator counts are adjustable independently. The response and prediction comparisons keep the eight-estimator ensemble. Changing the estimator count requires a new workspace for that method. Choose **report** to compute the paper tables and a separate report ZIP from all available records. Original sample sizes remain visible in the table comparisons. Use **auto** for the study and controls fields when switching back to the model pipeline.

### Cost and recovery

The rate and allowance are estimates entered by the operator. The notebook cannot read or cap billing. Enter the current rate from Colab for each new runtime. Include the time already spent connecting. The timer includes setup from the first settings cell and persists if the last cell is repeated in the same kernel. Training stops after the current update or evaluation case once time expires. Allow extra time for transfer. A kernel restart resets the timer, so update the remaining allowance before resuming. To prevent a paid idle runtime, disconnect it explicitly once the ZIP is safely downloaded.

Local runtime storage disappears when Colab recycles the session. Resume by supplying the previous trusted snapshot's SHA-256 and uploading the file when prompted. Use the same profile. A checkpoint from a different schedule is incompatible. Keep exports even if Colab saves notebook outputs.
"""

CHECK = """#@title 5 · Check the remaining time and run a timed segment
import runpy, time, math
comparison_stage = stage in ("baselines","controls","numerics","report")
if comparison_stage:
    env.update(TAB_ENSEMBLE="8", TAB_PERM_ENSEMBLE=str(permutation_estimators),
               TAB_SHAP_ENSEMBLE=str(shap_estimators), TAB_CHUNK_CELLS="60000")
Allowance = runpy.run_path(str(PROJECT / "selectpfn" / "budget.py"))["Allowance"]
if not (math.isfinite(already_connected_minutes) and already_connected_minutes >= 0 and reserve_minutes >= 1):
    raise ValueError("Verify the connection time and leave at least one minute for export.")
guard = Allowance(cap=units_for_this_runtime, used=0, balance=units_for_this_runtime,
                  rate=displayed_units_per_hour, reserve=0, transfer_minutes=reserve_minutes)
elapsed = max(0, time.monotonic()-budget_clock) + already_connected_minutes*60
allowed = guard.minutes(session_minutes, elapsed)
if not dry_run and profile!="check" and allowed < 1:
    raise RuntimeError("Time allowance exhausted. Save existing files and release the runtime.")
requested_minutes = session_minutes if (dry_run or profile=="check") else allowed
if profile=="check":
    workers=0
if device=="cuda":
    gib=torch.cuda.get_device_properties(0).total_memory / 2**30
    training_microbatch_cells=380000 if gib>=35 else 215000 if gib>=21 else 147000
    workers=3 if gib>=35 else 2
print("Planned minutes",requested_minutes," | Budget headroom for export",reserve_minutes,"minutes")
if profile!="check":
    print("Estimated compute units for this segment", round(guard.estimate(requested_minutes),3))
"""

COMPARE = """
if comparison_stage:
    options = ["--profile",profile,"--stage",stage,"--study",studies,"--methods",control_methods]
    if not dry_run and stage != "report":
        run_python("scripts/colab_deps.py", *options)
        now = time.monotonic()-budget_clock + already_connected_minutes*60
        if profile!="check":
            requested_minutes = guard.minutes(session_minutes, now)
            if requested_minutes < 1:
                raise RuntimeError("Time allowance exhausted during setup. Release the runtime.")
    if stage=="report":
        report_folder = RUN_DIR / "report"
        if dry_run:
            print("Preview of report generation", RUN_DIR / "results", "to", report_folder)
        else:
            run_python("-m","selectpfn.report","--root", RUN_DIR/"results","--out", report_folder,
                       "--verify-rounding","--family-panel",panel)
            export_path=shutil.make_archive(str(NOTEBOOK_HOME/("SelectPFN-tables-"+profile)),
                                            "zip", root_dir=report_folder)
            print("Tables",export_path,hashlib.sha256(Path(export_path).read_bytes()).hexdigest())
            if on_colab and download_snapshot:
                files.download(str(export_path))
    else:
        args = ["-m","selectpfn.plan","--work",RUN_HOME, *options, "--jobs",control_jobs,
                "--minutes",requested_minutes]
        if profile!="check":
            args.extend(["--panel",panel])
        if dry_run:
            args.append("--dry-run")
        run_python(*args)
else:
"""


def build(target=None):
    target = Path(target) if target is not None else TARGET
    if target.suffix != ".ipynb":
        raise ValueError("Choose a notebook with an .ipynb suffix")
    b = nb.read("docs/notebooks/archive/SelectPFN_Studies.ipynb", as_version=4)
    # The preview needs no paid accelerator. Select a GPU explicitly for training.
    b.metadata.pop("accelerator", None)
    b.metadata.colab.name = target.name
    b.cells[0].source = INTRO
    b.cells[1].source = OPTIONS.strip()
    b.cells[2].source = GUIDE
    digest, encoded, total = payload()
    source = b.cells[4].source
    a, bpos = source.index("DIGEST = "), source.index("raw = base64.b64decode(PAYLOAD)")
    wrapped = "\n".join(textwrap.wrap(encoded, 100))
    b.cells[4].source = source[:a] + f'DIGEST = "{digest}"\nPAYLOAD = """\n{wrapped}\n"""\n' + source[bpos:]
    launch = b.cells[6].source.split("\n", 1)[1]
    old_gate = 'raise RuntimeError("Choose a GPU runtime or use the check profile.")'
    assert old_gate in launch
    launch = launch.replace(
        old_gate,
        'print("Timed CPU session. Expect fewer completed steps. GPU training is faster.")\n'
        '    workers = 0',
    )
    assert '"--minutes",session_minutes' in launch
    launch = launch.replace('"--minutes",session_minutes', '"--minutes",requested_minutes')
    launch = launch.replace(
        "if not dry_run:\n    RUN_DIR.mkdir",
        'else:\n    args.extend(["--panel",panel])\nif not dry_run:\n    RUN_DIR.mkdir',
    )
    assert 'args.extend(["--panel",panel])' in launch
    b.cells[6].source = CHECK + COMPARE + textwrap.indent(launch, "    ")
    b.cells[
        7
    ].source += '\nif profile!="check" and not dry_run:\n    print("Download the ZIP before disconnecting. Allocated GPU time can still consume units.")'
    for i, cell in enumerate(b.cells):
        cell.id = f"budget-{i:02d}"
        if cell.cell_type == "code":
            compile(cell.source, f"budget-{i}", "exec")
    nb.validate(b)
    target.parent.mkdir(parents=True, exist_ok=True)
    nb.write(b, target)
    print(target, len(b.cells), "cells", total, "files", digest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TARGET)
    build(parser.parse_args().out)
