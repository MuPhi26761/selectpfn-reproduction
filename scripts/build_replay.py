"""Create a Colab CPU replay notebook sealed to the current record ZIP.

The only external input is the public-material experiment record archive.
The records cannot carry code. The notebook embeds source and reference
measurements separately, with individual hashes checked before comparison.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import nbformat as nb

from scripts.package import BASE, OUT, STAMP, checksum

TARGET = BASE / "docs/notebooks/archive/SelectPFN_Replay.ipynb"
EXPECTED = OUT / "SelectPFN-records.zip"
PROOF = OUT / "verification"
HEADER = """# SelectPFN · Recalculate the results on CPU

**Bin Luo, [arXiv 2610.21950v1](https://arxiv.org/abs/2610.21950v1) · Independent reproduction**

Use a **CPU runtime**. No GPU, model fitting, weights, package downloads or Drive connection are required in a standard Colab environment with the listed packages. The runtime still counts toward any usage limits on your account.

1. Keep **SelectPFN-records.zip** from the same release as this notebook. It contains the case-level experimental records.
2. Run all cells. If Colab asks for the file, choose that ZIP. You can instead place it in the Files pane first.
3. The notebook checks the SHA-256 digest, then recomputes the reports and verifies the stored comparisons. This can take several minutes. The last two cells let you explore or download the rebuilt reports.

Use **SelectPFN_Budget.ipynb** to train a new model. This notebook answers a different question. Do the saved case-level results regenerate the reported estimates, intervals and plotted points? An exact replay of the independent analysis does not establish equality to the author’s results.
"""

SETUP = """#@title 1 · Choose the matching records archive
records_path = "SelectPFN-records.zip" #@param {type:"string"}
download_reports = True #@param {type:"boolean"}
import hashlib, importlib.util, io, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath

if sys.version_info < (3, 11):
    raise RuntimeError("Use Python 3.11 or newer.")
modules = ("torch", "numpy", "scipy", "sklearn", "pandas", "matplotlib", "pyarrow")
missing = [m for m in modules if importlib.util.find_spec(m) is None]
if missing:
    raise RuntimeError("Missing libraries. See the project pyproject.toml. " + ", ".join(missing))
on_colab = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
records = Path(records_path).expanduser().resolve()
archive_hash = "@@HASH@@"
archive_bytes = @@BYTES@@
print("Expected records", archive_bytes, "bytes", archive_hash)
if not records.is_file() and on_colab:
    from google.colab import files
    uploaded = files.upload()
    try:
        if len(uploaded) != 1:
            raise ValueError("Select only the release records ZIP.")
        records = Path(next(iter(uploaded))).resolve()
    finally:
        del uploaded
if not records.is_file():
    raise FileNotFoundError("Set records_path to the matching SelectPFN-records.zip")
with records.open("rb") as f:
    if records.stat().st_size!=archive_bytes or hashlib.file_digest(f, "sha256").hexdigest()!=archive_hash:
        raise ValueError("Different release or damaged ZIP. Use the records from the same snapshot.")
workspace = Path(tempfile.mkdtemp(prefix="selectpfn-replay-"))
print("Records confirmed. Temporary report directory", workspace)
"""

SOURCE = '''#@title 2 · Check the embedded Python code and comparison files
import base64
blob=base64.b64decode("""@@DATA@@""")
if hashlib.sha256(blob).hexdigest()!="@@CODE@@":
    raise ValueError("Notebook source digest mismatch")
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    for info in z.infolist():
        name=PurePosixPath(info.filename)
        if not name.parts or name.parts[0] not in {"scripts","selectpfn","output","reference"} or ".." in name.parts:
            raise ValueError("Unexpected file path")
        if name.suffix not in {".py",".csv",".json"} or info.file_size>30000000:
            raise ValueError("Unexpected file type or size")
        target=workspace/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as f:
            f.write(z.read(info))
    print("Unpacked",len(z.namelist()),"verified project files")
del blob
manifest = json.loads((workspace/"output/verification/record_manifest.json").read_text())
if manifest["archive_sha256"] != archive_hash:
    raise ValueError("Manifest disagrees with the notebook")
print("Reports", [s["report"] for s in (manifest,*manifest["secondary"])])
'''

RUN = """#@title 3 · Rebuild estimates, uncertainty, figures and diagnostics
from IPython.display import display, SVG
import pandas as pd
env=dict(os.environ)
env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(workspace), MPLBACKEND="Agg",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
run_dir=Path(tempfile.mkdtemp(dir=workspace))
result=run_dir/"SelectPFN-recalculated.zip"
check=run_dir/"replay.json"
cmd=[sys.executable,"-u","-m","scripts.replay_records","--archive",str(records),
     "--out",str(check),"--tables-zip",str(result)]
with (run_dir/"summary.log").open("w") as log:
    process=subprocess.Popen(cmd,cwd=workspace,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in process.stdout:
        log.write(line)
        if line.startswith("Comparison "):
            print(line.rstrip(),flush=True)
    if process.wait():
        print((run_dir/"summary.log").read_text()[-2500:])
        raise RuntimeError("Replay stopped. Inspect the mismatch above.")
proof=json.loads(check.read_text())
print("Verified archive members",proof["verified_members"])
print("All checked numerical files byte-identical",proof["byte_identical"])
recalculated={"output/report":proof["files"],**proof["secondary"]}
view=[]
for title,details in {**recalculated,"Additional checks":proof["panels"]}.items():
    view.append({"Report":title,"Checked files":len(details),
        "Byte-identical":sum(x["byte_identical"] for x in details.values()),
        "Largest accepted numeric difference":max([r.get("max_abs",0) for r in details.values()]+[0])})
display(pd.DataFrame(view))
print("CSV numeric checks use relative tolerance 1e-10 and absolute tolerance 1e-12 on eligible columns.")
print("Comparison is against the independent release. See the next cell for paper values.")
"""

EXPLORE = """#@title 4 · Inspect one table, figure or text comparison
report = "output/budget/report" #@param @@REPORTS@@
show = "Table" #@param ["Table","Figure","Text","Coverage","Checkpoint comparisons","Across schedules"]
number = 1 #@param {type:"integer"}
if report not in recalculated:
    raise ValueError("Choose one of the reports listed above.")
if show=="Table" and not 1<=number<=20:
    raise ValueError("Tables run from 1 to 20.")
if show=="Figure" and not 1<=number<=6:
    raise ValueError("Figures run from 1 to 6.")
with zipfile.ZipFile(result) as z:
    def data(name):
        return pd.read_csv(io.BytesIO(z.read(name)),keep_default_na=False)
    if show=="Figure":
        display(SVG(z.read(f"{report}/figures/figure-{number}.svg").decode("utf-8")))
        rows=data(report+"/markers.csv")
        rows=rows[rows["figure"]==number]
    elif show=="Table":
        rows=data(report+"/comparison.csv")
        rows=rows[rows["table"]==number]
        if number==14:
            print("The training distribution is a specification. It has no fitted estimates.")
    elif show=="Text":
        rows=data(report+"/prose.csv")
    elif show=="Coverage":
        rows=data(report+"/jobs.csv").drop(columns=["cli_for_fresh_paper_run"],errors="ignore")
    elif show=="Across schedules":
        if not 1<=number<=20:
            raise ValueError("Select a table from 1 to 20.")
        print("Each column uses the training schedule in its heading. Shared controls may repeat.")
        rows=data("output/compare/results.csv")
        rows=rows.loc[rows["section"]=="Table "+str(number),
                      ["row","metric","statistic","published"]+[c for c in rows if c.endswith("_value")]]
        if number==14:
            print("The training distribution is a specification. It has no fitted estimates.")
    elif show=="Checkpoint comparisons":
        print("Shared diagnostic across schedules. Changes use paired cases.")
        rows=data("output/verification/panels/checkpoint_pairs.csv")
        rows=rows[rows["group"]=="all"]
    else:
        raise ValueError("Use a listed view.")
    with pd.option_context("display.max_rows",250,"display.max_columns",30,"display.precision",6):
        display(rows.reset_index(drop=True))
print("A blank measured entry means that an estimate was unavailable. Reduced schedules remain separate.")
"""

DOWNLOAD = """#@title 5 · Save the regenerated reports
with result.open("rb") as f:
    print(result.name, result.stat().st_size, "bytes",hashlib.file_digest(f,"sha256").hexdigest())
print("Extract the ZIP and open output/compare/index.html for all schedules or output/budget/report/index.html for the adapted study.")
if download_reports and on_colab:
    from google.colab import files
    files.download(str(result))
else:
    print(result)
"""


def collect(raw):
    # The record archive never supplies Python. Select only source and reference checks.
    sources = set()
    for folder in ("selectpfn", "scripts"):
        sources.update((BASE / folder).glob("*.py"))
    for suffix in ("*.json", "*.csv"):
        sources.update((BASE / "reference").glob(suffix))
    sources.add(PROOF / "record_manifest.json")
    for spec in (raw, *raw["secondary"]):
        for file, sha in spec["report_sha256"].items():
            path = BASE / spec["report"] / file
            if checksum(path) != sha:
                raise ValueError(f"Stale measured report {path}")
            sources.add(path)
    for name, sha in raw["panels"]["files"].items():
        path = PROOF / "panels" / name
        if checksum(path) != sha:
            raise ValueError(f"Stale measured panel {path}")
        sources.add(path)
    return sources


def payload(sources):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for path in sorted(sources):
            rel = path.relative_to(BASE).as_posix()
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to(BASE)
                or path.suffix not in (".py", ".csv", ".json")
                or path.stat().st_size > 30000000
            ):
                raise ValueError("Unexpected replay source")
            z.writestr(zipfile.ZipInfo(rel, STAMP), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    digest = hashlib.sha256(data.getvalue()).hexdigest()
    blob = base64.encodebytes(data.getvalue()).decode("ascii")
    return digest, blob


def build(dest=TARGET):
    raw = json.loads((PROOF / "record_manifest.json").read_text())
    if checksum(EXPECTED) != raw["archive_sha256"]:
        raise ValueError("Unexpected records archive")
    digest, blob = payload(collect(raw))
    names = [r["report"] for r in (raw, *raw["secondary"])]
    if "output/budget/report" not in names or "checkpoint_pairs.csv" not in raw["panels"]["files"]:
        raise ValueError("Freeze the new checkpoint study before creating the notebook")
    b = nb.v4.new_notebook(
        metadata=dict(
            colab=dict(name=dest.name),
            accelerator="CPU",
            kernelspec=dict(display_name="Python 3", name="python3", language="python"),
        )
    )
    for i, text in enumerate(
        [
            HEADER,
            SETUP.replace("@@HASH@@", raw["archive_sha256"]).replace(
                "@@BYTES@@", str(EXPECTED.stat().st_size)
            ),
            SOURCE.replace("@@DATA@@", blob).replace("@@CODE@@", digest),
            RUN,
            EXPLORE.replace("@@REPORTS@@", json.dumps(names)),
            DOWNLOAD,
        ]
    ):
        id_ = f"replay{i:02d}"
        if i:
            compile(text, f"cell-{i}", "exec")
            cell = nb.v4.new_code_cell(text, id=id_, metadata=dict(id=id_, cellView="form"))
        else:
            cell = nb.v4.new_markdown_cell(text, id=id_, metadata=dict(id=id_))
        b.cells.append(cell)
    nb.validate(b)
    nb.write(b, dest)
    info = dict(
        filename=dest.name,
        sha256=checksum(dest),
        archive_sha256=raw["archive_sha256"],
        payload_sha256=digest,
        reports=names,
        size=dest.stat().st_size,
    )
    (PROOF / "replay_notebook.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, default=TARGET)
    build(arg.parse_args().out)
