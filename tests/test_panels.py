"""Checks for duplicate rows, stale scores and mixed trajectory snapshots."""

import json

import pytest

from scripts import panel_audit
from selectpfn.data import grid


def test_truncated_or_duplicate_solver_panel(tmp_path):
    record = {"key": next(iter(grid("main", 1))).key}
    path = tmp_path / "ard_path.jsonl"
    row = json.dumps(record)
    path.write_text(row)
    with pytest.raises(ValueError, match="incomplete"):
        panel_audit.verify_rows(path, "ard_path", "main")
    path.write_text(row + "\n")
    assert panel_audit.verify_rows(path, "ard_path", "main") == [record]
    path.write_text((row + "\n") * 2)
    with pytest.raises(ValueError, match="order"):
        panel_audit.verify_rows(path, "ard_path", "main")


def test_path_comparison_checks_every_earlier_point():
    scores = {"auprc": 0.65, "auroc": 0.81}
    identity = {"n": 100, "p": 50, "fingerprint": "test"}
    output = {"key": "A", **identity, "path": {"80": scores, "160": scores}}
    base = {"A": {**identity, **scores}}
    panel_audit.path_check([output], [80, 160], base)
    with pytest.raises(ValueError, match="limits"):
        panel_audit.path_check([output], [80, 160, 320], base)
    with pytest.raises(ValueError, match="history"):
        panel_audit.path_check([output], [80, 160], base, {"A": {"path": {"80": {"auprc": 0.61}}}})
    with pytest.raises(ValueError, match="Unpaired"):
        panel_audit.path_check([{**output, "p": 200}], [80, 160], base)


def test_frozen_inputs_and_replay_folder_are_separate(tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        panel_audit.recalculate(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="no measured"):
        panel_audit.recalculate(tmp_path, tmp_path, tmp_path / "copy")


def test_repeated_tree_fits_allow_only_clock_changes(tmp_path):
    from scripts.check_trees import verify

    a, b = tmp_path / "original.jsonl", tmp_path / "repeated.jsonl"
    row = dict(key="a", seconds=5.0, indices=[1, 3], method_seed="45")
    a.write_text(json.dumps(row) + "\n")
    b.write_text(json.dumps(dict(row, seconds=3.0)) + "\n")
    assert verify(a, b, 1)["completed"]
    for update in (dict(method_seed="0"), dict(indices=[2, 3]), dict(key="b")):
        b.write_text(json.dumps({**row, **update}) + "\n")
        with pytest.raises(ValueError, match="differs"):
            verify(a, b, 1)
    b.write_text('{"key":"unfinished')
    assert verify(a, b, 1)["repeated"] == 0
