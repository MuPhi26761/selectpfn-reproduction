"""Execute the CPU Colab notebook with its matching dataset in a fresh Jupyter kernel."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

from scripts.build_replay import BASE, EXPECTED, PROOF, TARGET
from scripts.package import checksum


def execute():
    proof = json.loads((PROOF / "replay_notebook.json").read_text())
    if checksum(EXPECTED) != proof["archive_sha256"] or checksum(TARGET) != proof["sha256"]:
        raise ValueError("The notebook and data must come from the same release")
    book = nb.read(TARGET, as_version=4)
    nb.validate(book)
    if len(book.cells) != 6 or any(c.get("outputs") for c in book.cells):
        raise ValueError("Unexpected notebook state")
    scratch = BASE / "tmp" / "replay-tests"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        work = Path(folder)
        os.environ.pop("PYTHONPATH", None)
        for key, name in dict(
            TMPDIR="tmp",
            JUPYTER_RUNTIME_DIR="kernel",
            IPYTHONDIR="ipy",
            MPLCONFIGDIR="mpl",
            XDG_CACHE_HOME="cache",
        ).items():
            (work / name).mkdir()
            os.environ[key] = str(work / name)
        (work / EXPECTED.name).symlink_to(EXPECTED)
        # Exercise the same forms against all regenerated reports, then switch
        # between views without running the expensive computation a second time.
        for choice, num in (
            ("Figure", 6),
            ("Coverage", 1),
            ("Text", 1),
            ("Checkpoint comparisons", 1),
            ("Across schedules", 1),
        ):
            src = (
                book.cells[4]
                .source.replace('show = "Table"', f'show = "{choice}"')
                .replace("number = 1", f"number = {num}")
            )
            book.cells.append(nb.v4.new_code_cell(src))
        book.cells.append(nb.v4.new_code_cell('assert len(rows)>0; print("All six views rendered")'))
        print("Starting Jupyter", proof["sha256"], flush=True)
        client = NotebookClient(
            book, timeout=3200, kernel_name="python3", resources={"metadata": {"path": str(work)}}
        )
        client.execute()
        streams = "\n".join(
            o.text for c in book.cells for o in c.get("outputs", []) if o.output_type == "stream"
        )
        if "All six views rendered" not in streams:
            raise ValueError("Missing client output")
        (archive,) = list(work.rglob("SelectPFN-recalculated.zip"))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt export")
            audit = json.loads(z.read("verification.json"))
            if not audit["byte_identical"] or audit["records_sha256"] != proof["archive_sha256"]:
                raise ValueError("Report archives differ")
            names = set(z.namelist())
            if audit["aligned_entries"] != 1929:
                raise ValueError("The cross-schedule inventory changed")
            for part in ("results.csv", "index.html"):
                if z.read("output/compare/" + part) != (BASE / "output/compare" / part).read_bytes():
                    raise ValueError(f"Rebuilt cross-schedule comparison differs at {part}")
            for report in proof["reports"]:
                needed = {
                    report + "/" + p
                    for p in ("index.html", "comparison.csv", "jobs.csv", "prose.csv", "markers.csv")
                }
                needed.update(f"{report}/figures/figure-{n}.svg" for n in range(1, 7))
                if not needed <= names:
                    raise ValueError(f"Missing report parts {sorted(needed - names)}")
            if any(Path(name).suffix not in (".csv", ".json", ".svg", ".png", ".html") for name in names):
                raise ValueError("Unnecessary source or records in the report output")
        result = dict(
            **proof,
            jupyter="local CPU",
            views=6,
            aligned_entries=audit["aligned_entries"],
            report_count=len(proof["reports"]),
            figures=6 * len(proof["reports"]),
            checked_records_members=audit["verified_members"],
            byte_identical=audit["byte_identical"],
            export_members=len(names),
        )
        if checksum(TARGET) != result["sha256"]:
            raise ValueError("Notebook changed while executing")
        (PROOF / "tested_replay_notebook.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    execute()
