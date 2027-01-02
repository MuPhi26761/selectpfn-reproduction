"""Exercise the budget notebook offline, including a hard refusal on zero time."""

from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import nbformat

from scripts.test_studies import digest, execute

BOOK = Path("docs/notebooks/SelectPFN_Budget.ipynb")


def configured(**changes):
    book = nbformat.read(BOOK, as_version=4)
    assert book.metadata.get("accelerator") is None
    for name, val in changes.items():
        s, k = re.subn(rf"^{name} = .*?(?= #@param)", f"{name} = {val!r}", book.cells[1].source, flags=re.M)
        assert k == 1
        book.cells[1].source = s
    return book


def verify(proof=Path("output/verification/budget_notebook.json")):
    os.environ.pop("PYTHONPATH", None)
    tmp = Path("tmp/notebook-tests").resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=tmp))
    print("Workspace", work, flush=True)
    msg = execute(configured(), work / "preview")
    commands = [s for s in msg.splitlines() if s.startswith("Starting ")]
    assert len(commands) == 36 and sum("evaluate/" in v for v in commands) == 18
    assert msg.count("--panel balanced") == 18, msg[-400:]
    assert not list((work / "preview").rglob("*.pt"))
    print("Preview", len(commands), "train and evaluate commands", flush=True)
    params = dict(
        stage="pipeline", models="main-0", studies="main,prediction", profile="check", dry_run=False
    )
    small = work / "small"
    run = execute(configured(**params), small)
    (first,) = small.glob("SelectPFN-studies-check-*.zip")
    assert digest(first) in run

    def read(z):
        return {
            p.split("/")[-2]: z.read(p) for p in z.namelist() if "/results/" in p and p.endswith(".jsonl")
        }

    with zipfile.ZipFile(first) as z:
        assert z.testzip() is None
        assert "check/checkpoints/main-0/model-12.pt" in z.namelist()
        data = read(z)
        assert set(data) == {"main", "prediction"} and all(len(v.splitlines()) == 2 for v in data.values())
    print("Four smoke-test cases", flush=True)
    second_run = execute(configured(**params), small)
    second = sorted(small.glob("SelectPFN-studies-check-*.zip"))[-1]
    assert digest(second) in second_run
    with zipfile.ZipFile(second) as z:
        assert read(z) == data
    assert "Starting train/main-0" not in second_run
    plan = execute(configured(stage="baselines"), work / "baselines")
    assert "--study main --methods tab_perm --jobs 1 --reps 1" in plan
    assert "--study low --methods tab_shap --jobs 1 --reps 1" in plan
    assert "--study response --methods tab_all --jobs 1 --reps 10" in plan
    assert not list((work / "baselines").rglob("*.pt"))
    print("Preview of comparison methods", flush=True)
    execute(
        configured(
            stage="baselines", studies="support", control_methods="ols", profile="check", dry_run=False
        ),
        small,
    )
    third = sorted(small.glob("SelectPFN-studies-check-*.zip"))[-1]
    with zipfile.ZipFile(third) as z:
        extra = read(z)
        assert len(extra.pop("support").splitlines()) == 3 and extra == data
    print("OLS control", flush=True)
    execute(configured(stage="report", profile="check", dry_run=False), small)
    with zipfile.ZipFile(small / "SelectPFN-tables-check.zip") as z:
        assert {"index.html", "comparison.csv", "coverage.csv", "jobs.csv"} <= set(z.namelist())
        assert b"support,ols,3," in z.read("coverage.csv")
        assert b"main,main-0,2," in z.read("coverage.csv")
    print("Archived report", flush=True)
    from nbclient.exceptions import CellExecutionError

    try:
        execute(configured(dry_run=False, units_for_this_runtime=0.01), work / "no-time")
    except CellExecutionError as exc:
        assert "Time allowance exhausted" in str(exc), str(exc)[-440:]
    else:
        raise AssertionError("Empty budget was accepted")
    assert not list((work / "no-time").rglob("*.pt"))
    checks = dict(
        sha256=digest(BOOK),
        preview_commands=commands,
        preview_profile="budget",
        panel="balanced",
        preview_did_not_train=True,
        local_profile="check",
        smoke_cases=4,
        checkpoint_updates=12,
        repeat_identical=True,
        control_cases=3,
        comparison_preview=True,
        report_archive=True,
        exhausted_budget_blocked=True,
        check_zip_sha256=digest(first),
    )
    proof.parent.mkdir(parents=True, exist_ok=True)
    proof.write_text(json.dumps(checks, indent=2) + "\n")
    print("OK", checks["sha256"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=BOOK)
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    if args.book != BOOK and args.proof is None:
        parser.error("Provide a separate --proof for an alternative notebook")
    BOOK = args.book
    verify(args.proof) if args.proof else verify()
