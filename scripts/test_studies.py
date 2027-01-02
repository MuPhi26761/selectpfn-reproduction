"""Execute the standalone suite on CPU, export, restore and re-evaluate in a clean kernel."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from scripts.check_runs import audit

NOTEBOOK = Path("docs/notebooks/archive/SelectPFN_Studies.ipynb")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configured(**changes):
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    for k, v in changes.items():
        settings, n = re.subn(rf"^{k} = .*?(?= #@param)", f"{k} = {v!r}", book.cells[1].source, flags=re.M)
        assert n == 1, k
        book.cells[1].source = settings
    return book


def execute(book, work):
    work.mkdir(parents=True, exist_ok=True)
    for k, v in dict(
        JUPYTER_RUNTIME_DIR="jupyter", IPYTHONDIR="ipython", MPLCONFIGDIR="mpl", XDG_CACHE_HOME="cache"
    ).items():
        os.environ[k] = str(work / v)
    nbformat.validate(book)
    client = NotebookClient(
        book, timeout=420, kernel_name="python3", resources={"metadata": {"path": str(work)}}
    )
    client.execute()
    return "\n".join(o.text for c in book.cells for o in c.get("outputs", ()) if o.output_type == "stream")


def main():
    scratch = Path("tmp/notebook-tests").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(dir=scratch))
    os.environ.pop("PYTHONPATH", None)
    os.environ["JUPYTER_PLATFORM_DIRS"] = "1"
    out = Path("output/verification")
    out.mkdir(exist_ok=True, parents=True)
    # The paper preview must cover 17 training commands and 18 evaluation commands.
    preview = configured(profile="paper", stage="all", dry_run=True)
    dry = execute(preview, base / "preview")
    lines = [x for x in dry.splitlines() if " -m selectpfn." in x]
    ntrain = sum(" -m selectpfn.train " in x for x in lines)
    neval = sum(" -m selectpfn.evaluate " in x for x in lines)
    assert (ntrain, neval) == (17, 18), (ntrain, neval, dry[-800:])
    assert not list((base / "preview").rglob("*.pt"))
    print("Paper preview", ntrain, "training and", neval, "evaluation commands", flush=True)
    options = dict(
        profile="check",
        stage="pipeline",
        models="main-0",
        studies="main,low,support,sweep,calibration,prediction,support_predict",
        eval_precision="fp32",
        workers=0,
        session_minutes=5,
    )
    fingerprints = []
    snapshot = None
    for rep in range(2):
        work = base / f"test-{rep}"
        book = configured(**options)
        if rep:
            assert snapshot is not None
            # Exercise the actual Colab import cell with a local in-memory file picker.
            # No Drive or network access is required.
            book.cells[5].source = (
                f"""
class LocalPicker:
    @staticmethod
    def upload():
        return {{"snapshot.zip":Path({str(snapshot)!r}).read_bytes()}}
files=LocalPicker()
resume_sha256={digest(snapshot)!r}
on_colab=True
"""
                + book.cells[5].source
                + "\non_colab=False\n"
            )
        stdout = execute(book, work)
        assert "Segment complete" in stdout, stdout[-1200:]
        base_run = work / "SelectPFN-runs" / "check"
        measured = audit(base_run / "results")
        assert measured["counters"]["records"] == 14
        (archive,) = list(work.glob("SelectPFN-studies-check-*.zip"))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            names = set(z.namelist())
            assert "check/checkpoints/main-0/model-12.pt" in names
            assert not any(n.endswith("latest.pt") for n in names)
            assert all(n.endswith((".json", ".jsonl", ".pt")) for n in names)
            hashes = {k: hashlib.sha256(z.read(k)).hexdigest() for k in sorted(names)}
        fingerprints.append(hashes)
        print("Pass", rep + 1, len(hashes), "snapshot files", measured["counters"], flush=True)
        if not rep:
            snapshot = archive
            for c in book.cells:
                for o in c.get("outputs", ()):
                    if o.output_type == "stream":
                        o.text = o.text.replace(str(work), "./local-check").replace(
                            sys.executable, "python"
                        )
                c.metadata.pop("execution", None)
            nbformat.write(book, out / "SelectPFN_Studies.executed.ipynb")
        else:
            assert "Starting train/" not in stdout and "Verified" in stdout
    assert fingerprints[0] == fingerprints[1], "Restoring changed measured inputs or outputs"
    evidence = dict(
        studies_sha256=digest(NOTEBOOK),
        settings=options,
        preview_train=ntrain,
        preview_eval=neval,
        clean_restore=True,
        unchanged=True,
        passes=2,
        snapshot_contents=fingerprints[0],
        counters=measured["counters"],
    )
    (out / "studies.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("New kernel restored the snapshot and retained all measured values.")


if __name__ == "__main__":
    main()
