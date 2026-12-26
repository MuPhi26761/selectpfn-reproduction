"""Execute the independent continuation notebook on CPU with a real Colab checkpoint."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import nbformat as nb

from scripts.build_continuation import PROOF, TARGET
from scripts.continuation_bundle import restore
from scripts.main_continuation import KIT, KIT_HASH, SPLIT, counts
from scripts.package import checksum
from scripts.test_studies import execute


def test_copy(folder, source, sha, stop):
    book = nb.read(TARGET, as_version=4)
    nb.validate(book)
    book.cells[2].source = (
        book.cells[2]
        .source.replace('mode = "Aperçu"', 'mode = "Entraîner"')
        .replace('"recover-main-0-paper-48067.zip"', repr(str(source.resolve())))
        .replace('resume_sha256 = ""', "resume_sha256 = " + repr(sha))
    )
    book.cells[3].source = (
        book.cells[3]
        .source.replace("until_step = 80000", f"until_step = {stop}")
        .replace("confirmed_free_runtime = False", "confirmed_free_runtime = True")
    )
    book.cells.append(
        nb.v4.new_code_cell("""
assert receipt["step"] == until_step and device=="cpu"
confirmed_free_runtime=False
try:
    allowance()
except ValueError:
    pass
else:
    raise AssertionError("Missing budget should stop paid work")
displayed_balance=10.0
authorized_session_units=0.1
displayed_units_per_hour=2.0
assert allowance()==0
authorized_session_units=10.0
assert allowance()==minutes
print("Allowance checks OK")
""")
    )
    print("Starting clean CPU runtime", stop, flush=True)
    log = execute(book, folder)
    (archive,) = list(folder.glob("SelectPFN-continuation-*.zip"))
    fingerprint = checksum(archive)
    if fingerprint not in log or "Allowance checks OK" not in log:
        raise ValueError("Notebook did not confirm digest or budget guard")
    info = restore(archive, fingerprint, folder / "restore")
    if any(info[k] != v for k, v in counts(stop).items()) or info["full_schedule"]:
        raise ValueError("Wrong endpoint or training metadata")
    if info["history"][-1]["device"] != "cpu":
        raise ValueError("Use CPU for this disposable check")
    print("Checked", stop, fingerprint, flush=True)
    return archive, info


def check():
    import torch

    torch.set_num_threads(1)
    os.environ.pop("PYTHONPATH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    proof = json.loads((PROOF / "continuation-notebook.json").read_text())
    if proof["sha256"] != checksum(TARGET) or checksum(KIT) != KIT_HASH:
        raise ValueError("Use the checked notebook with its real checkpoint")
    scratch = Path("tmp/notebook-tests").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        os.environ["TMPDIR"] = str(root)
        book = nb.read(TARGET, as_version=4)
        log = execute(book, root / "preview")
        if "Aperçu terminé" not in log or list(root.rglob("*.pt")):
            raise ValueError("Preview touched training state")
        source, first = test_copy(root / "first", KIT, "", SPLIT + 1)
        archive, second = test_copy(root / "second", source, checksum(source), SPLIT + 2)
        if second["weights"] == first["weights"] or second["history"][:-1] != first["history"]:
            raise ValueError("Failed optimizer continuation")
        result = dict(
            **proof,
            device="local CPU",
            sha_after_first=checksum(source),
            sha_after_second=checksum(archive),
            first_step=first["step"],
            second_step=second["step"],
            preview=True,
            allowance_checks=3,
            optimizer_continuation=True,
            updates_discarded=True,
        )
    if checksum(KIT) != KIT_HASH or checksum(TARGET) != proof["sha256"]:
        raise ValueError("Input changed during execution")
    (PROOF / "tested-continuation-notebook.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    check()
