"""Build the portable, self-contained Colab notebook. It bundles only audited project sources."""

from __future__ import annotations

import base64
import io
import textwrap
import zipfile
from hashlib import sha256
from pathlib import Path

import nbformat as nb


def payload():
    files = sorted(p for p in Path("selectpfn").glob("*") if p.suffix in (".cpp", ".R", ".py"))
    files.extend(
        Path("reference") / f
        for f in (
            "targets.csv",
            "markers.csv",
            "tables.json",
            "inline.json",
            "inline_usage.json",
            "figure6_refit.json",
        )
    )
    files.extend(
        Path("scripts") / name
        for name in (
            "colab_deps.py",
            "ard_path.py",
            "panel_audit.py",
            "design_c_marginals.py",
            "bart_bootstrap.py",
            "colab_segment.py",
            "restore_host.py",
            "run_studies.py",
            "fast_eval.py",
            "check_draws.py",
            "check_shap.py",
            "check_studies.py",
            "held_invariance.py",
            "theory_checks.py",
            "design_contributions.py",
            "check_colab.py",
            "check_runs.py",
            "check_trees.py",
            "compare_hosts.py",
            "rounding_audit.py",
            "tie_sensitivity.py",
            "toy_uncertainty.py",
            "compute_budget.py",
            "budget_plan.py",
            "budget_panel.py",
            "budget_analysis.py",
            "budget_cloud.py",
            "runtime_budget.py",
            "compute_usage.py",
            "cloud_metrics.py",
            "package.py",
            "extend_panel.py",
            "extended_results.py",
            "seed_stability.py",
            "redraw.py",
            "replay_audit.py",
            "neural_sensitivity.py",
            "response_ranges.py",
            "gp_ard_sensitivity.py",
            "gp_ard_check.py",
            "gp_controls.py",
            "gp_mixtures.py",
            "dart_sensitivity.py",
            "gp_eigencheck.py",
            "gp_reliability.py",
            "knockoff_audit.py",
            "gp_precision.py",
            "meta_law.py",
            "progression.py",
            "test_registry.py",
        )
    )
    files.extend(sorted(Path("tests").glob("test_*.py")))
    files.extend(
        [
            Path("docs/technical/methodology.md"),
            Path("docs/technical/theory.md"),
            Path("reference/implied_auprc.csv"),
        ]
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in files:
            assert p.is_file() and not p.is_symlink() and not p.is_absolute()
            z.writestr(
                zipfile.ZipInfo(str(p)), p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    raw = buf.getvalue()
    return sha256(raw).hexdigest(), base64.b64encode(raw).decode(), len(files)


def build():
    digest, code, count = payload()
    cells = []

    def md(s):
        cells.append(nb.v4.new_markdown_cell(textwrap.dedent(s).strip()))

    def py(s, form=False):
        meta = {"cellView": "form"} if form else {}
        cells.append(nb.v4.new_code_cell(textwrap.dedent(s).strip(), metadata=meta))

    md("""
    # SelectPFN · training and experiments on Colab
    **Independent implementation of [Bin Luo, arXiv 2610.21950v1](https://arxiv.org/abs/2610.21950v1)**

    Run all cells unchanged to train a tiny two-layer model, evaluate selection and prediction on new data, fit an oracle least-squares baseline and generate a comparison ledger. This check is a software test. Its numbers are excluded from full-scale matches.

    For a research run, select a GPU runtime, set **profile** to **paper**, choose **stage** and **model_run**, and enable **save_to_drive** to persist checkpoints across sessions. Start with **train** and **main-0**. Rerun the same settings after reconnecting. The cell budget, curriculum and learning-rate schedule continue from the last completed update. Google sets [changing runtime and GPU limits](https://research.google.com/colaboratory/faq.html). Several sessions may be needed for a single model.

    The notebook contains the implementation and published comparison targets. It needs no GitHub account or manuscript upload. Baselines fetch the public data or weights that they use. The original seed hash, network used in design D and author checkpoints are unavailable. A run can test the reported findings without guaranteeing identical values.
    """)
    py(
        """
    #@title 1 · Choose the experiment
    profile = "check" #@param ["check","short","compact","paper"]
    stage = "all" #@param ["all","train","evaluate","baselines","numerics","controls","report"]
    model_run = "main-0" #@param ["main-0","large","main-1","main-2","ablation","omega-00-0","omega-01-0","omega-01-1","omega-03-0","omega-03-1","omega-12-0","omega-12-1","omega-30-0","omega-30-1","knockoff","gp","gp-large","all"]
    study = "auto" #@param {type:"string"}
    methods = "auto" #@param {type:"string"}
    save_to_drive = False #@param {type:"boolean"}
    import_resume_bundle = False #@param {type:"boolean"}
    import_training_export = False #@param {type:"boolean"}
    bundle_sha256 = "" #@param {type:"string"}
    session_minutes = 300 #@param {type:"integer"}
    checkpoint_every = 250 #@param {type:"integer"}
    microbatch_cells = 30000 #@param {type:"integer"}
    workers = 2 #@param {type:"integer"}
    profile_gpu_memory = False #@param {type:"boolean"}
    concurrent_controls = "" #@param {type:"string"}
    cpu_jobs = 1 #@param {type:"integer"}
    shard = 0 #@param {type:"integer"}
    shards = 1 #@param {type:"integer"}
    dry_run = False #@param {type:"boolean"}
    """,
        True,
    )
    md("""
    ### What the settings do

    | Profile | Training load | Intended use |
    |---|---|---|
    | check | 12 steps, 32 channels and 2 layers | Confirm the complete workflow on CPU or GPU |
    | short | Original architecture, one twentieth of the steps, about 4,096 cells, up to 100 input features and 400 rows before pairing | Exploratory comparison across model families |
    | compact | Same widths and step counts, about 16,000 cells per update | Lower compute experiment, reported separately |
    | paper | About 350,000 cells per update, 50 → 200 → 500 feature curriculum | Primary reproduction protocol |

    **microbatch_cells** controls memory. Gradients are weighted by the number of tasks and accumulated before clipping and stepping. This leaves the effective batch size unchanged. Reduce this setting if memory is tight. A single table stays intact. The implementation uses native bfloat16 when supported, scaled float16 on older CUDA hardware, and float32 on CPU.

    **profile_gpu_memory** enables a timed training segment for a single model with automatic activation checkpointing based on the accelerator's VRAM. It logs the measured compute time, waiting time for data and peak memory. On a 40 GB A100 the research run can use **microbatch_cells = 380000** with **workers = 5**. Set **session_minutes** to the available time, leaving a margin for setup and export. To use spare CPU cores for separate comparisons you can specify **concurrent_controls** such as **lassonet=3,rf=2**. These comparison files live in a separate **cloud-controls/results** folder. The default field is blank.

    | Stage | Values for study and methods |
    |---|---|
    | train | Select a model. The registry includes all 17 runs with three main seeds, nine combinations of prior weights and seeds, the ablation, large, paired and GP networks. The GP run retains its 25k and 100k models, or 1,250 and 5,000 on the short schedule. |
    | evaluate | Choose the corresponding completed run. Auto selects the appropriate studies. Examples include main, low, sweep, support, support_predict, calibration, prediction, known, response, gp, sign and knockoff. |
    | baselines | Set study to main, low, known, response, prediction or support. Choose an allowed method or comma-separated methods from the menu printed below. |
    | numerics | Set study to moments, openml, toy, meta, gp, gpard, dart, audit or auto. Exact GP enumeration can take many CPU hours. |
    | controls | Use rf, lasso or auto for the knockoff controls. |
    | report | Combine disjoint shards and regenerate all comparisons and charts from saved records. |
    | all | At research scale this runs training and evaluation for the chosen model, plus every control and numerical study. Choose model_run **all** for the complete multi-session campaign. Check mode runs only a short demonstration. |

    Use the same profile and shard count throughout a campaign. Give different evaluators distinct zero-based shards, then run **report** on their shared directory. Never run two trainers on the same checkpoint directory. With **dry_run** enabled you can inspect the complete command list without installing optional dependencies or launching experiments.

    **Continue a local training run.** Choose **compact**, **train** and **main-0** for the supplied compact checkpoint. Enable **import_resume_bundle**, optionally paste the SHA-256 from the companion file, and upload the trusted training ZIP when prompted. Disable the import toggle after a successful transfer. A complete checkpoint is ready to evaluate. An incomplete one can resume training. Import verifies the architecture, schedule, tensor shapes, optimizer steps and file integrity. Existing progress is preserved. The resume bundle is different from the general results export.
    """)
    py(
        """
    #@title 2 · Prepare the workspace and persistent storage
    from pathlib import Path
    import base64, hashlib, io, json, os, shutil, subprocess, sys, zipfile
    import torch

    if sys.version_info < (3, 11):
        raise RuntimeError("Use a Python 3.11 or newer runtime.")
    try:
        from google.colab import drive, files
        on_colab = True
    except ImportError:
        on_colab = False
    if "NOTEBOOK_HOME" not in globals():
        NOTEBOOK_HOME = Path("/content") if on_colab else Path.cwd()
    if save_to_drive:
        if not on_colab:
            raise RuntimeError("Drive mounting is available in Google Colab only.")
        drive.mount("/content/drive")
        RUN_HOME = Path("/content/drive/MyDrive/SelectPFN-reproduction-v1")
    else:
        RUN_HOME = NOTEBOOK_HOME / "SelectPFN-runs"
    RUN_HOME.mkdir(parents=True, exist_ok=True)
    RUN_DIR = RUN_HOME / profile
    print("PyTorch", torch.__version__)
    print("Accelerator", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("Storage", RUN_DIR)
    if not save_to_drive and on_colab:
        print("Ephemeral storage. Download your files before the runtime is recycled.")
    if not torch.cuda.is_available() and profile != "check" and stage in ("train","evaluate","all"):
        print("Research-scale model runs will be very slow on CPU. Select a GPU from Runtime > Change runtime type.")
    """,
        True,
    )
    py(
        '''
    #@title 3 · Restore the embedded source archive and verify SHA-256
    DIGEST = "REPLACE_DIGEST"
    PAYLOAD = """REPLACE_PAYLOAD"""
    raw = base64.b64decode(PAYLOAD)
    assert hashlib.sha256(raw).hexdigest() == DIGEST, "Corrupted source archive"
    PROJECT = NOTEBOOK_HOME / ("selectpfn-src-" + DIGEST[:12])
    PROJECT.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for item in z.infolist():
            dest = (PROJECT / item.filename).resolve()
            assert dest.is_relative_to(PROJECT.resolve())
            dest.parent.mkdir(exist_ok=True, parents=True)
            data = z.read(item)
            if dest.exists() and dest.read_bytes() != data:
                raise RuntimeError(f"Local changes to {dest}. Preserve them before restoring this version.")
            if not dest.exists():
                dest.write_bytes(data)
        print("Verified",len(z.namelist()),"files in",PROJECT)
    del raw, PAYLOAD
    OPTIONAL = PROJECT / "optional"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PROJECT),str(OPTIONAL)]),
               PFN_OPTIONAL=str(OPTIONAL), PFN_ASSETS=str(NOTEBOOK_HOME / "SelectPFN-assets"),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               LINEAR_DEVICE="cuda" if torch.cuda.is_available() else "cpu", TAB_DEVICE="auto")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def run_python(*argv):
        cmd = [sys.executable,"-u",*map(str,argv)]
        proc = subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,cmd)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            raise

    run_python("-c", "from selectpfn.bench import STUDIES; print('Baseline menu'); [print(k, v) for k,v in STUDIES.items()]")
    ''',
        True,
    )
    cells[-1].source = (
        cells[-1]
        .source.replace("REPLACE_DIGEST", digest)
        .replace("REPLACE_PAYLOAD", "\n" + textwrap.fill(code, 104) + "\n")
    )
    md("""
    ### Training and resumption

    The data generator is indexed by step, seed and task. A saved state contains model parameters, optimizer moments, precision scaler, schedule position and cumulative task counts. Checkpoints use a temporary file followed by replacement. The 25,000-step GP checkpoint is preserved through the warm start. If a session ends unexpectedly, launch the same notebook with the same settings and storage location.

    To bring back CPU controls and the GPU state together, use a fresh session with **import_training_export** enabled. Enter the original export SHA-256 in **bundle_sha256**. Upload one trusted training archive that includes checkpoints, performance logs and any concurrent controls. Only use this option before model evaluation. Use **import_resume_bundle** for a single-model resume ZIP. Choose just one of these two options.

    The preparation cell installs optional tools only for the chosen controls. It uses public R packages, [LinearPFN](https://github.com/schiekiera/LinearPFN), [TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-reg), [LassoNet](https://github.com/lasso-net/lassonet), and OpenML data as required. Downloaded datasets and foundation-model weights are checked against SHA-256 digests.
    """)
    py(
        """
    #@title Optional · Continue a trusted local run
    if (import_resume_bundle or import_training_export) and not dry_run:
        if import_training_export and (import_resume_bundle or not bundle_sha256.strip()):
            raise ValueError("Select one import option and include the training export's SHA-256.")
        if model_run == "all":
            raise ValueError("Select the single model matching your bundle.")
        if not on_colab:
            raise RuntimeError("Outside Colab, use python -m selectpfn.transfer restore.")
        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError("Upload one trusted resume ZIP.")
        data = next(iter(uploaded.values()))
        checksum = hashlib.sha256(data).hexdigest()
        target = NOTEBOOK_HOME / ("trusted-resume-" + checksum + ".zip")
        if not target.exists():
            target.write_bytes(data)
        del data, uploaded
        print("Archive SHA-256",checksum)
        if import_training_export:
            run_python("scripts/restore_host.py",target,"--work",RUN_HOME,
                       "--profile",profile,"--name",model_run,"--sha256",bundle_sha256.strip())
        else:
            run_python("-m","selectpfn.transfer","restore","--archive",target,"--work",RUN_HOME,
                       "--profile",profile,"--run",model_run,"--sha256",bundle_sha256.strip() or checksum)
        import_resume_bundle = False
        import_training_export = False
    """,
        True,
    )
    py(
        """
    #@title 4 · Prepare optional baseline dependencies and show the run budget
    if not dry_run:
        run_python("scripts/colab_deps.py","--stage",stage,"--study",study,
                   "--profile",profile,"--methods",methods)
    run_python("-c", "from selectpfn.plan import configs; import sys; "
               "cfgs=[x for x in configs(sys.argv[1]) if sys.argv[2] in ('all',x['name'])]; "
               "print('Run              Width   Layers    Steps    Cells/update'); "
               "[print('%-16s %5d %7d %8d %12d'%(c['name'],c['model']['width'],c['model']['layers'],c['steps'],c['cells'])) for c in cfgs]",
               profile,model_run)
    """,
        True,
    )
    py(
        """
    #@title 5 · Run or resume
    command = ["-m","selectpfn.plan","--work",RUN_HOME,"--profile",profile,
               "--stage",stage,"--run",model_run,"--study",study,"--methods",methods,
               "--device",device,"--minutes",session_minutes,"--micro-cells",microbatch_cells,
               "--save-every",checkpoint_every,"--workers",workers,"--jobs",cpu_jobs,
               "--shard",shard,"--shards",shards]
    if dry_run:
        command.append("--dry-run")
    if profile_gpu_memory and stage == "train" and not dry_run:
        if model_run == "all" or session_minutes <= 0 or device != "cuda":
            raise ValueError("Select one model, a positive session time and a CUDA runtime for profiling.")
        run_python("scripts/colab_segment.py", "--work", RUN_HOME, "--profile", profile, "--run", model_run,
                   "--device", device, "--workers", workers, "--minutes", session_minutes,
                   "--micro-cells", microbatch_cells, "--save-every", checkpoint_every,
                   "--memory", "--controls", concurrent_controls.strip())
    else:
        run_python(*command)
    """,
        True,
    )
    py(
        """
    #@title 6 · Inspect progress and verify the saved results
    from IPython.display import display, SVG
    import csv
    for log in sorted((RUN_DIR/"checkpoints").glob("*/training.jsonl")):
        lines = log.read_text().splitlines()
        if not lines:
            continue
        record = json.loads(lines[-1])
        print(log.parent.name, "last logged update", record["step"], "tasks", record["tasks"],
              "selection BCE", round(record["selection_bce"],4), "prediction NLL", round(record["prediction_nll"],4))
    report = RUN_DIR/"report"
    if not dry_run and (RUN_DIR/"results").exists() and stage not in ("all","report","train"):
        run_python("-m","selectpfn.plan","--work",RUN_HOME,"--profile",profile,"--stage","report")
    if (report/"comparison.csv").exists():
        with (report/"comparison.csv").open(newline="") as fp:
            comparisons = list(csv.DictReader(fp))
        assert len(comparisons) == 1465
        print("Coverage",json.loads((report/"summary.json").read_text())["statuses"])
        print("Paper   Measured   Status     Method / metric")
        visible = [r for r in comparisons if r["display"] and r["statistic"]=="estimate" and r["kind"]=="performance"]
        for r in visible[:18]:
            print(f"{r['published']:7} {r['display']:10} {r['status']:10} {r['row']} / {r['metric']}")
        for chart in sorted((report/"figures").glob("*.svg")):
            display(SVG(filename=str(chart)))
        print("Full report",report/"index.html")
    elif not dry_run:
        print("Run evaluate after a model finishes. Use report to compare the saved results.")
    """,
        True,
    )
    md("""
    ### Export

    Each dataset has its own record. Repeated runs skip completed identities. Evaluation stops if a checkpoint digest changes in the same results directory. To compare a different model snapshot, keep a separate experiment directory. The CSV separates sample counts, rounded values, interval endpoints, partial coverage and reduced schedules.

    For a short run you can optionally export results and resumable training states below. Long campaigns are better kept in Drive. Reports use relative paths, so keep the figures directory alongside the HTML file when unpacking.
    """)
    py(
        """
    #@title 7 · Optional export
    download_results = False #@param {type:"boolean"}
    include_checkpoints = False #@param {type:"boolean"}
    export_resume_bundle = False #@param {type:"boolean"}
    if export_resume_bundle:
        if model_run == "all":
            raise ValueError("Choose one model for a resume bundle.")
        resume = NOTEBOOK_HOME / (model_run + "-" + profile + "-resume.zip")
        run_python("-m","selectpfn.transfer","pack","--profile",profile,"--run",model_run,
                   "--source",RUN_DIR/"checkpoints"/model_run,"--archive",resume)
        if on_colab:
            files.download(str(resume))
    if download_results and RUN_DIR.exists():
        archive = NOTEBOOK_HOME / ("SelectPFN-" + profile + "-results.zip")
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as out:
            for name in ["report","results","checkpoints"]:
                for item in sorted((RUN_DIR/name).rglob("*")):
                    if not item.is_file() or item.is_symlink() or item.suffix==".partial":
                        continue
                    if item.suffix==".pt" and not include_checkpoints:
                        continue
                    out.write(item,item.relative_to(RUN_HOME))
            if profile_gpu_memory and concurrent_controls.strip():
                for item in sorted((RUN_HOME/"cloud-controls"/"results").rglob("*")):
                    if item.is_file() and not item.is_symlink() and item.suffix in (".json",".jsonl"):
                        out.write(item,item.relative_to(RUN_HOME))
        print(archive, archive.stat().st_size, "bytes")
        if on_colab:
            files.download(str(archive))
    """,
        True,
    )
    for i, c in enumerate(cells):
        c.id = f"selectpfn-{i:02d}"
    book = nb.v4.new_notebook(
        cells=cells,
        metadata=dict(
            kernelspec={"name": "python3", "language": "python", "display_name": "Python 3"},
            language_info={"name": "python"},
            colab={"name": "SelectPFN_Colab.ipynb", "provenance": []},
            accelerator="GPU",
        ),
    )
    nb.validate(book)
    for c in cells:
        if c.cell_type == "code":
            compile(c.source, "<cell>", "exec")
    nb.write(book, "docs/notebooks/SelectPFN_Colab.ipynb")
    print("Notebook", len(cells), "cells with", count, "embedded files, digest", digest)


if __name__ == "__main__":
    build()
