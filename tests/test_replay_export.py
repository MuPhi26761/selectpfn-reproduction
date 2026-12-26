"""A portable replay contains generated tables, figures and an audit, never Python or raw records."""

import json
import zipfile

import pytest

from scripts.replay_records import save_regenerated


def test_export_formats(tmp_path):
    root = tmp_path / "recalculated"
    (root / "figures").mkdir(parents=True)
    for name in ("index.html", "comparison.csv", "figures/test.svg", "data.jsonl", "script.py", "model.pt"):
        (root / name).write_text("data")
    out = tmp_path / "export.zip"
    audit = {"verified_members": 2}
    save_regenerated(out, {"output/budget/report": root}, audit)
    with zipfile.ZipFile(out) as z:
        assert set(z.namelist()) == {
            "output/budget/report/" + k for k in ("index.html", "comparison.csv", "figures/test.svg")
        } | {"verification.json"}
        assert json.loads(z.read("verification.json")) == audit
    with pytest.raises(FileExistsError):
        save_regenerated(out, {"output/budget/report": root}, audit)
    for key in ("", "runs", "output/../s", "/output/f", "output/./data"):
        with pytest.raises(ValueError):
            save_regenerated(tmp_path / "bad.zip", {key: root}, audit)
