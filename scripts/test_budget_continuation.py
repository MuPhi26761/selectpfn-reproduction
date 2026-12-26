"""Run one short, disposable local notebook segment from a real budget checkpoint.

An integrity-checked copy is restored into a new notebook working directory.
The original archive, optimizer state and research working tree are read only.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from scripts.check_studies import restore
from scripts.test_budget_notebook import BOOK, configured
from scripts.test_studies import digest, execute


def test_segment(source, expected, model, out):
    os.environ.pop("PYTHONPATH", None)
    tmp = Path("tmp/notebook-tests").resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as working:
        work = Path(working)
        # Use a read-verified copy as if this snapshot had just been transferred.
        folder = work / "SelectPFN-runs"
        before = restore(source, "budget", expected, folder)
        a = before["runs"][model]
        assert not a["complete"] and a["schedule_verified"]
        print("Restored", model, a["last"]["step"], flush=True)
        book = configured(stage="train", models=model, dry_run=False, session_minutes=1)
        text = execute(book, work)
        (recovered,) = work.glob("SelectPFN-studies-budget-*.zip")
        key = digest(recovered)
        assert key in text
        after = restore(recovered, "budget", key, work / "restored")
        b = after["runs"][model]
        assert a["last"]["step"] < b["last"]["step"] <= b["steps"]
        assert b["schedule_verified"] and a["steps"] == b["steps"]
        assert expected == digest(source)
        proof = dict(
            book_sha256=digest(BOOK),
            input_sha256=expected,
            export_sha256=key,
            schedule="budget",
            model=model,
            device="cpu",
            minutes=1,
            step_before=a["last"]["step"],
            step_after=b["last"]["step"],
            tasks_added=b["last"]["tasks"] - a["last"]["tasks"],
            cells_added=b["last"]["cells"] - a["last"]["cells"],
            schedule_verified=True,
            disposable_copy=True,
            research_archive_unchanged=True,
        )
        out.write_text(json.dumps(proof, indent=2) + "\n")
        print(proof, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--model", default="omega-00-0")
    p.add_argument("--out", type=Path, default=Path("output/verification/budget_continuation.json"))
    a = p.parse_args()
    test_segment(a.archive, a.sha256, a.model, a.out)
