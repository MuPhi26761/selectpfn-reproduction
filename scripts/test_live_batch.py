"""Verify the additional Colab cell against the originally uploaded source."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from scripts.check_studies import restore

NOTEBOOK = Path("output/colab/SelectPFN_Colab.submitted.ipynb")
CONTINUATION = Path("output/colab/studies_cell.py")


def test():
    book = json.loads(NOTEBOOK.read_text())
    cell = CONTINUATION.read_text()
    with tempfile.TemporaryDirectory(dir="tmp") as work:
        home = Path(work).resolve()
        state = {"NOTEBOOK_HOME": home}
        for i in [1, 3, 4]:
            src = "".join(book["cells"][i]["source"])
            exec(compile(src, "cell_" + str(i), "exec"), state)
        assert (
            not state["on_colab"]
            and state["DIGEST"] == "2018f6dcc9c4385232259ea1ac0d8a002523bb08bb6f4cb13c1897c431ef486f"
        )
        for name in ["run_studies.py", "colab_segment.py", "fast_eval.py"]:
            source = Path("output/colab") if name == "run_studies.py" else Path("scripts")
            (home / name).write_bytes((source / name).read_bytes())
        # Reuse the same checksum-verified public files during offline testing.
        if Path("data").is_dir():
            cache = state["PROJECT"] / "data"
            cache.mkdir(exist_ok=True)
            for f in Path("data").glob("*.parquet"):
                shutil.copyfile(f, cache / f.name)
        state["device"] = "cpu"
        for k, v in [
            ("batch_minutes = 0", "batch_minutes = 3"),
            ('batch_profile = "paper"', 'batch_profile = "check"'),
            ('batch_stage = "evaluate"', 'batch_stage = "all"'),
            ("batch_limit = 0", "batch_limit = 1"),
            ("batch_workers = 3", "batch_workers = 0"),
        ]:
            assert k in cell
            cell = cell.replace(k, v)
        state["clear_output"] = lambda **kw: None
        exec(compile(cell, "studies_cell.py", "exec"), state)
        assert not state["result"]
        result = restore(state["bdest"], "check", state["bsha"], home / "restore")
        assert result["runs"]["main-0"]["complete"]
        assert result["measurements"]["counters"]["records"] == 9
        gp = cell.replace('batch_models = "main-0"', 'batch_models = "gp"').replace(
            'batch_stage = "all"', 'batch_stage = "gp_first"'
        )
        exec(compile(gp, "studies_gp_first.py", "exec"), state)
        assert not state["result"]
        second = restore(state["bdest"], "check", state["bsha"], home / "restore_gp")
        assert second["runs"]["gp"]["last"]["step"] == 12 == state["target"]
        assert second["runs"]["main-0"] == result["runs"]["main-0"]
        assert second["measurements"]["counters"]["records"] == 9
        pred = gp.replace('batch_stage = "gp_first"', 'batch_stage = "prediction"')
        exec(compile(pred, "studies_gp_predict.py", "exec"), state)
        assert not state["result"]
        final = restore(state["bdest"], "check", state["bsha"], home / "restore_gp_pred")
        assert final["runs"] == second["runs"]
        assert final["measurements"]["counters"]["records"] == 10
        result["gp_first_checked"] = second["runs"]["gp"]
        result["prediction_checked"] = final["measurements"]["counters"]
        result.update(
            cell_sha256=hashlib.sha256(CONTINUATION.read_bytes()).hexdigest(), base_sha256=state["DIGEST"]
        )
        Path("output/verification/studies_continuation.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(result["measurements"]["counters"])


if __name__ == "__main__":
    test()
