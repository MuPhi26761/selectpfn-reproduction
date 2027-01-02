"""Run the public paper preview and a two-stage software check in fresh kernels."""

from copy import deepcopy
from pathlib import Path
import json
import os
import tempfile
import zipfile
import nbformat
from scripts.test_studies import digest, execute


def test_notebook():
    book_file = Path("docs/notebooks/archive/SelectPFN_GP.ipynb")
    os.environ.pop("PYTHONPATH", None)
    scratch = Path("tmp/notebook-tests").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(dir=scratch))
    book = nbformat.read(book_file, as_version=4)
    transcript = execute(book, base / "preview")
    names = [line.split()[1] for line in transcript.splitlines() if line.startswith("Starting ")]
    print("Preview", names, flush=True)
    assert names == ["train/gp/25000", "evaluate/gp/25000", "train/gp/100000", "evaluate/gp/100000"]
    assert not list((base / "preview").rglob("*.pt"))
    book = nbformat.read(book_file, as_version=4)
    config = book.cells[1].source
    book.cells[1].source = (
        config.replace("profile = 'paper'", "profile = 'check'")
        .replace("dry_run = True", "dry_run = False")
        .replace("workers = 2", "workers = 0")
    )
    assert "profile = 'check'" in book.cells[1].source
    assert "dry_run = False" in book.cells[1].source
    # The shipping 12-update smoke test intentionally has only one milestone.
    # First run that test unchanged, then extend its schedule in a temporary
    # extracted copy so both training and evaluation paths actually execute.
    smoke = base / "smoke"
    preview = execute(deepcopy(book), smoke)
    single = list(smoke.glob("SelectPFN-studies-check-*.zip"))
    assert len(single) == 1 and digest(single[0]) in preview
    with zipfile.ZipFile(single[0]) as z:
        assert z.testzip() is None
        assert "check/checkpoints/gp/model-12.pt" in z.namelist()
        assert len(z.read("check/results/gp/gp-25k.jsonl").splitlines()) == 2
    book.cells[4].source += """
plan_file = Path(PROJECT) / "selectpfn/plan.py"
source = plan_file.read_text()
assert source.count('cells=1600, steps=12,') == 1
plan_file.write_text(source.replace('cells=1600, steps=12,', 'cells=1600, steps=16,'))
"""
    work = base / "small"
    message = execute(book, work)
    print(message[-590:], flush=True)
    got = list(work.glob("SelectPFN-studies-check-*.zip"))
    assert len(got) == 1 and digest(got[0]) in message
    with zipfile.ZipFile(got[0]) as z:
        assert z.testzip() is None
        models = sorted(p for p in z.namelist() if "/gp/model-" in p)
        results = {
            p: len(z.read(p).splitlines())
            for p in z.namelist()
            if "/results/gp/" in p and p.endswith(".jsonl")
        }
        assert set(models) == {f"check/checkpoints/gp/model-{k}.pt" for k in [4, 16]}, models
        assert results == {f"check/results/gp/gp-{k}k.jsonl": 2 for k in [25, 100]}, results
    output = dict(
        notebook_sha256=digest(book_file),
        paper_preview=names,
        default_check=dict(steps=12, cases=2, archive_sha256=digest(single[0])),
        extended_check=dict(
            override="12 to 16 steps in temporary check profile",
            models=models,
            cases=results,
            archive_sha256=digest(got[0]),
        ),
    )
    Path("output/verification/gp_notebook.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    test_notebook()
