"""Check the Colab evaluation-only launcher on an isolated, disposable tiny checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

from scripts.check_studies import checksum, restore
from selectpfn.data import REAL


def run(source):
    script = Path("output/colab/paired_evaluation.py")
    source_file = source / "check/checkpoints/main-0/model-12.pt"
    weights = checksum(source_file)
    with tempfile.TemporaryDirectory(dir="tmp") as parent:
        folder = Path(parent).resolve()
        nb = folder / "SelectPFN_Budget.ipynb"
        shutil.copyfile("docs/notebooks/SelectPFN_Budget.ipynb", nb)
        setup = "".join(json.loads(nb.read_bytes())["cells"][4]["source"])
        source_id = re.search(r'DIGEST = "([a-f0-9]{64})"', setup)[1][:12]
        target = folder / "paper-evaluation" / ("selectpfn-src-" + source_id) / "data"
        target.mkdir(parents=True)
        for n, _, _, digest in REAL.values():
            path = Path("data", f"{n}.parquet")
            if path.exists():
                assert checksum(path) == digest
                shutil.copyfile(path, target / path.name)
        runtime = {"device": "cuda", "NOTEBOOK_HOME": folder, "RUN_HOME": source.resolve()}
        exec(script.read_text(), runtime)
        assert "panel_env" not in runtime
        test = (
            script.read_text()
            .replace("panel_minutes = 0", "panel_minutes = 4")
            .replace("panel_units = 0.0", "panel_units = 1.5")
        )
        test = (
            test.replace('"paper/checkpoints/main-0"', '"check/checkpoints/main-0"')
            .replace("80000", "12")
            .replace('profile="paper"', 'profile="check"')
        )
        try:
            exec(test, runtime)
        except AssertionError:
            pass
        else:
            raise ValueError("Unverified model accepted")
        test = test.replace('model_file_sha256 = ""', 'model_file_sha256 = "' + weights + '"')
        for panel in ("balanced", "paper"):
            exec(test.replace('paper_panel = "balanced"', f'paper_panel = "{panel}"'), runtime)
            env = runtime["panel_env"]
            assert env["device"] == "cpu" and env["status"] == 0 and env["stage"] == "evaluate"
            assert env["RUN_HOME"] != runtime["RUN_HOME"]
            destination = folder / ("recover-" + panel)
            manifest = restore(env["dest"], "check", env["checksum"], destination)
            assert (
                manifest["runs"]["main-0"]["states"]["model-12.pt"]["sha256"]
                == weights
                == checksum(source_file)
            )
            observed = {
                f.relative_to(destination).as_posix(): checksum(f)
                for f in destination.glob("check/results/*/*.jsonl")
            }
            assert len(observed) == 9
            if panel == "balanced":
                first = observed
            else:
                assert first == observed
        report = dict(
            source=weights,
            cell_sha256=checksum(script),
            device="cpu",
            profile="check",
            isolated=True,
            rejected_unverified=True,
            training_unchanged=True,
            files=len(observed),
            repeated_records_identical=True,
        )
        Path("output/verification/paired_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_export", type=Path)
    run(parser.parse_args().check_export)
