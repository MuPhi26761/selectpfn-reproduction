"""Verify that the optional Colab cell uses only its own model and output directories."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from scripts.check_studies import verify_root
from selectpfn.data import REAL


def main():
    home = Path("output/colab")
    script = (home / "budget_cell.py").read_text()
    with tempfile.TemporaryDirectory(dir="tmp") as temp:
        folder = Path(temp).resolve()
        book = folder / "SelectPFN_Budget.ipynb"
        book.write_bytes(b"{}")
        ns = {"NOTEBOOK_HOME": folder, "device": "cuda", "models": "untouched"}
        exec(script, ns)
        launch = script.replace("adapt_minutes = 0", "adapt_minutes = 4")
        try:
            exec(launch, ns)
        except AssertionError:
            pass
        else:
            raise ValueError("Unverified notebook accepted")
        shutil.copyfile("docs/notebooks/SelectPFN_Budget.ipynb", book)
        setup = "".join(json.loads(book.read_bytes())["cells"][4]["source"])
        source_id = re.search(r'DIGEST = "([a-f0-9]{64})"', setup)[1][:12]
        target = folder / "budget-validation" / ("selectpfn-src-" + source_id) / "data"
        target.mkdir(parents=True)
        cached = 0
        for number, _, _, digest in REAL.values():
            matrix = Path("data", f"{number}.parquet")
            if matrix.exists():
                assert hashlib.sha256(matrix.read_bytes()).hexdigest() == digest
                shutil.copyfile(matrix, target / matrix.name)
                cached += 1
        # Exercise every integration cell on a local 12-update check model.
        trial = launch.replace('models="main-0"', 'models="main-0", profile="check"')
        exec(trial, ns)
        env = ns["adapt_env"]
        assert ns["models"] == "untouched" and ns["device"] == "cuda"
        assert env["NOTEBOOK_HOME"] == folder / "budget-validation"
        assert not (folder / "SelectPFN-runs").exists()
        assert env["RUN_DIR"] == folder / "budget-validation/SelectPFN-runs/check"
        assert env["status"] == 0 and env["dest"].is_file()
        manifest = verify_root(env["RUN_HOME"], "check")
        assert manifest["runs"]["main-0"]["complete"]
        proof = dict(
            cell_sha256=hashlib.sha256(script.encode()).hexdigest(),
            notebook_sha256=hashlib.sha256(book.read_bytes()).hexdigest(),
            rejected_unverified=True,
            cached_matrices=cached,
            isolated=True,
            device=env["device"],
            steps=manifest["runs"]["main-0"]["last"]["step"],
            files=len(manifest["measurements"]["files"]),
            exported=True,
        )
        Path("output/verification/budget_runtime.json").write_text(json.dumps(proof, indent=2) + "\n")
        print(proof)


if __name__ == "__main__":
    main()
