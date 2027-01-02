"""Build the standalone companion notebook for running several research models per session."""

from __future__ import annotations

import textwrap

import nbformat as nb


def build():
    base = nb.read("docs/notebooks/SelectPFN_Colab.ipynb", as_version=4)
    cells = []

    def md(s):
        cells.append(nb.v4.new_markdown_cell(textwrap.dedent(s).strip()))

    def code(s):
        cells.append(nb.v4.new_code_cell(textwrap.dedent(s).strip(), metadata={"cellView": "form"}))

    md("""
    # SelectPFN · multi-model experiments
    This notebook runs the 17-model suite from the [independent reproduction of arXiv 2610.21950v1](https://arxiv.org/abs/2610.21950v1). Use the main notebook for individual benchmarks, numerical calculations and the full comparison report. Use this companion for timed batches of models.

    **Running all cells starts training and can use existing Colab compute units.** The default is the short schedule with the original model widths and depths. Use **dry_run** to preview commands. The paper schedule uses 350,000 cells per update and 1,040,000 updates across the 17 runs. The short schedule uses about 4,096 cells, at most 400 rows and 100 original features, and one twentieth of the steps. Short runs are exploratory.

    Use a GPU runtime. A timed segment resumes local saved states and exports new checkpoints, completed model weights and measurements. The notebook leaves Drive unmounted unless you opt in. Colab sets the actual runtime duration. Transfer snapshots before a new session. Keep each profile and source of control data separate.
    """)
    code("""
    #@title 1 · Set a session budget
    profile = "short" #@param ["short","compact","paper","check"]
    stage = "train" #@param ["train","pipeline","ranking","prediction","evaluate","all"]
    models = "all" #@param {type:"string"}
    studies = "auto" #@param {type:"string"}
    session_minutes = 45 #@param {type:"integer"}
    workers = 1 #@param {type:"integer"}
    cpu_controls = "" #@param {type:"string"}
    eval_precision = "auto" #@param ["auto","bf16","fp32"]
    max_prediction_cells = 180000 #@param {type:"integer"}
    automatic_gpu_memory = False #@param {type:"boolean"}
    training_microbatch_cells = 60000 #@param {type:"integer"}
    fast_draws = False #@param {type:"boolean"}
    save_to_drive = False #@param {type:"boolean"}
    dry_run = False #@param {type:"boolean"}
    resume_sha256 = "" #@param {type:"string"}
    download_snapshot = True #@param {type:"boolean"}
    """)
    md("""
    **Models** accepts a comma-separated list or **all**. The first runs are main-0, large, gp, knockoff and ablation, then the main seeds, gp-large and nine prior-weight runs. The order is fixed. Existing completed models are skipped. The **ranking** stage covers selection, calibration and knockoffs. **Prediction** covers held-out and GP studies, using 64 subset draws and batched attention with masked padding. **Evaluate** includes both. **All** schedules training followed by evaluation. The GP short checkpoints are retained at both 1,250 and 5,000 updates. Set **studies** to auto for recommended studies or choose names such as low,main,known.

    **For limited sessions**, choose **pipeline** and put the most important models first, e.g. **main-0,gp**. Training pauses at each paper checkpoint to evaluate it. A session can finish during a fit or an evaluation. Restore the downloaded archive in a fresh session and keep the same settings. Completed updates are skipped and evaluation processes only the missing cases. This order also runs the 25,000-step GP comparison before continuing to 100,000 updates on the paper profile.

    **Optional CPU work** uses spare cores on the same host. For example, **linear=2,exact=2** requests two linear-baseline workers and two exact GP enumeration workers. Other groups are trees, native, lassonet and rf. Use only one R group at once, either trees or linear. Workers use a separate cloud-controls directory. The CPU groups run until completion or the requested session length, even when GPU training finishes first. Allow time for package installation, final model saving and export.

    **Time and memory.** On an A100 with 40 GB, the paper-scale main model ran with **automatic_gpu_memory** and **training_microbatch_cells = 380000**. This changes how tasks are grouped within an update. The effective batch size stays fixed. Use smaller values on other accelerators. **fast_draws** uses a local C++17 inverse-CDF lookup for response draws. It retains all 64 draws, the original random stream and the original density mixture.

    **Restoring another session** requires a trusted snapshot from this notebook. Paste its SHA-256 into **resume_sha256** and supply the ZIP on request. Existing conflicting files are preserved. Clear the checksum field after import. Work in a fresh directory when switching backends or changing the evaluation precision. A measurement already bound to another checkpoint cannot be overwritten.
    """)
    cells.extend([base.cells[3], base.cells[4]])
    code("""
    #@title 4 · Optional restore
    from pathlib import PurePosixPath
    import tempfile
    if resume_sha256.strip() and not dry_run:
        if not on_colab:
            raise RuntimeError("Restore a trusted archive from the Colab file picker.")
        uploads=files.upload()
        assert len(uploads)==1
        data=next(iter(uploads.values()))
        assert hashlib.sha256(data).hexdigest()==resume_sha256.strip().lower()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert len(set(z.namelist()))==len(z.namelist())
            assert sum(i.file_size for i in z.infolist())<=8*1024**3
            entries=[]
            for item in z.infolist():
                key=PurePosixPath(item.filename)
                assert len(key.parts)>=3 and ".." not in key.parts and str(key)==item.filename
                assert (key.parts[0]==profile and key.parts[1] in ("checkpoints","results")) or key.parts[:2]==("cloud-controls","results")
                assert key.suffix in (".pt",".json",".jsonl")
                dest=(RUN_HOME/item.filename).resolve()
                assert dest.is_relative_to(RUN_HOME.resolve()) and item.file_size<1024**3
                if dest.exists() and dest.read_bytes()!=z.read(item):
                    raise FileExistsError(f"Different file at {dest}. Preserve the existing run.")
                entries.append((dest,item))
            for dest,item in entries:
                if not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
                        tmp.write(z.read(item))
                    os.replace(tmp.name,dest)
            print("Verified",len(entries),"files")
        del data,uploads
        resume_sha256=""
    """)
    code("""
    #@title 5 · Run models and show the latest measurement
    import time, datetime
    from IPython.display import clear_output
    if not dry_run and profile!="check" and device!="cuda":
        raise RuntimeError("Choose a GPU runtime or use the check profile.")
    assert session_minutes>0 and workers>=0
    args=[sys.executable,"-u","scripts/run_studies.py","--work",RUN_HOME,"--profile",profile,
          "--stage",stage,"--models",models,"--studies",studies,"--device",device,
          "--minutes",session_minutes,"--workers",workers,"--controls",cpu_controls.strip(),
          "--precision",eval_precision,"--max-cells",max_prediction_cells,
          "--micro-cells",training_microbatch_cells]
    if automatic_gpu_memory:
        args.append("--auto-memory")
    if fast_draws:
        args.append("--fast-draws")
    if dry_run:
        args.append("--dry-run")
    if profile=="check":
        args.extend(["--limit",2])
    if not dry_run:
        RUN_DIR.mkdir(exist_ok=True,parents=True)
        session_file=RUN_DIR/"segments.log"
    proc=subprocess.Popen(list(map(str,args)),cwd=PROJECT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    recent=[]
    try:
        job=""
        for line in proc.stdout:
            s=line.rstrip()
            recent.append(s)
            if dry_run:
                print(s)
                continue
            with session_file.open("a") as out:
                print(s,file=out)
            if s.startswith("Starting "):
                job=s
            if s.startswith(("Starting ","CPU ","Segment complete","Reached segment","Waiting for ")) or " ETA " in s or "s/step" in s:
                clear_output(wait=True)
                print(job,s,recent[0],sep="\\n",flush=True)
        status=proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    if status:
        print("\\n".join(recent[-24:]))
        print("A task failed. Inspect the error, keep saved records and resume after fixing it.")
    """)
    code("""
    #@title 6 · Inspect progress and retain a transferable snapshot
    import datetime
    if not dry_run:
        trained=[]
        for file in sorted((RUN_DIR/"checkpoints").glob("*/training.jsonl")):
            lines=file.read_text().splitlines()
            if lines:
                row=json.loads(lines[-1])
                name=file.parent.name
                goal=json.loads((file.parent/"config.json").read_text())["steps"]
                done=(file.parent/f"model-{goal}.pt").is_file()
                print(f"{name:15} {row['step']:7}/{goal:7} | {row['tasks']:,} tasks | BCE {row['selection_bce']:.4f}")
                if done:
                    trained.append(name)
        for directory in (RUN_DIR, RUN_HOME/"cloud-controls"):
            for f in sorted((directory/"results").glob("*/*.jsonl")):
                print(str(f.relative_to(RUN_HOME)), sum(1 for _ in f.open()))
        if download_snapshot:
            stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
            dest=NOTEBOOK_HOME/f"SelectPFN-studies-{profile}-{stamp}.zip"
            with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
                for folder in (RUN_DIR/"checkpoints",RUN_DIR/"results",RUN_HOME/"cloud-controls"/"results"):
                    for f in sorted(folder.rglob("*")):
                        if f.is_symlink() or not f.is_file() or f.suffix not in (".json",".jsonl",".pt"):
                            continue
                        # All completed model weights are retained. Adam buffers are needed for unfinished runs only.
                        if f.name=="latest.pt" and f.parent.name in trained:
                            continue
                        z.write(f,f.relative_to(RUN_HOME))
            with dest.open("rb") as fp:
                checksum=hashlib.file_digest(fp,"sha256").hexdigest()
            print(dest.name, dest.stat().st_size,"bytes",checksum)
            if on_colab:
                files.download(str(dest))
    """)
    for i, c in enumerate(cells):
        c.id = f"studies-{i:02d}"
        if c.cell_type == "code":
            compile(c.source, "<cell>", "exec")
    book = nb.v4.new_notebook(cells=cells, metadata=base.metadata)
    book.metadata.colab.name = "SelectPFN_Studies.ipynb"
    nb.validate(book)
    nb.write(book, "docs/notebooks/archive/SelectPFN_Studies.ipynb")
    print("Companion notebook", len(cells), "cells")


if __name__ == "__main__":
    build()
