"""Dry-run the L4 continuation from a later verified checkpoint."""

import base64
import re
import runpy
import shutil
import zipfile
from pathlib import Path

import nbformat
import pytest

from scripts import l4_fit as fit

SOURCE = Path("output/colab/main-0-paper-51039.zip")
LATEST = Path("output/colab/main-0-paper-53330.zip")
FOLDER = Path("output/colab/a100/recovery")


@pytest.mark.parametrize("k", [True, 1, 51038, 80000])
def test_bad_notebook_anchor(k):
    with pytest.raises(ValueError):
        fit.notebook(k)


@pytest.mark.skipif(not SOURCE.exists() or not LATEST.exists(), reason="Private production exports")
def test_restored_fit_uses_the_verified_local_archive(tmp_path):
    k = 53330
    folder = tmp_path / "source"
    book = fit.notebook(k, folder)
    assert book == fit.notebook(k, folder)
    doc = nbformat.read(book, as_version=4)
    nbformat.validate(doc)
    for cell in doc.cells[1:]:
        assert cell.metadata.cellView == "form" and cell.outputs == []
        values = {}
        exec(cell.source, values)
        assert values.get("fit_mode", values.get("gpu_mode")) == "idle"
        assert values.get("fit_step", values.get("gpu_step")) == k
    assert values["fit_sha"] == fit.digest(LATEST)
    payload = re.search(r"b64decode\('([^']+)'", cell.source)[1]
    (helper,) = folder.glob("SelectPFN-L4-fit-*.zip")
    assert base64.b64decode(payload, validate=True) == helper.read_bytes()
    assert fit.digest(helper) in cell.source
    mod = runpy.run_path(str(helper))
    assert mod["ANCHOR"] == k
    kit = folder / mod["KIT"]
    assert mod["KIT_SHA"] == fit.digest(kit)
    root = folder / ("a100-" + fit.digest(kit)[:14])
    with zipfile.ZipFile(kit) as z:
        z.extractall(root)
    assert mod["check_kit"](folder) == root
    with zipfile.ZipFile(root / "continuation.zip") as z:
        z.extractall(folder / "SelectPFN-runs")
    work = folder / "SelectPFN-runs" / fit.FOLDER
    mod["live_match"](root / "continuation.zip", fit.digest(LATEST), k, work)
    actual = mod["check_in_process"](
        helper, root, SOURCE.resolve(), fit.digest(SOURCE), root / "continuation.zip", fit.digest(LATEST)
    )
    assert actual["updates"] == 2291 and actual["previous"] == 51039
    (work / "PAUSE").touch()
    assert mod["run_fit"](helper, k, fit.digest(LATEST), 8, 2.73, 30, None, home=folder) == k
    with pytest.raises(ValueError):
        mod["run_fit"](helper, 51039, fit.digest(SOURCE), 1, 2.73, 30, None, home=folder)
    shutil.copyfile(kit, folder / "SelectPFN-L4-reprise-53331.zip")
    with pytest.raises(ValueError, match="different GPU or step"):
        fit.build(folder, k + 1, fit.digest(kit))
