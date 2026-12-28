"""Prevent partial, mixed-scale and intermediate cases entering the final estimate."""

import json

import pytest

from scripts import final_panel as panel
from scripts.learning_curve import cfg_at
from selectpfn.evaluate import COMMON


def test_nested_panel_uses_only_complete_extensions():
    first = {"a": b"1"}
    expected = ["a", "b", "c"]
    assert panel.nested(first, dict(first, b=b"2"), ["a"], expected) is first
    all_rows = dict(first, b=b"2", c=b"3")
    assert panel.nested(first, all_rows, ["a"], expected) is all_rows
    for wrong in ({}, {"b": b"2"}, dict(first, c=b"3"), dict(all_rows, a=b"0")):
        with pytest.raises(ValueError):
            panel.nested(first, wrong, ["a"], expected)
    with pytest.raises(ValueError):
        panel.nested(first, first, ["a", "b"], expected)


def test_intermediate_data_never_install(tmp_path):
    prior = {"step": 48067}
    with pytest.raises(ValueError, match="Intermediate"):
        panel.collect(tmp_path, prior, tmp_path / "out")
    with pytest.raises(ValueError, match="completed schedule"):
        panel.freeze(tmp_path, prior, tmp_path)
    with pytest.raises(ValueError, match="final weights"):
        panel.expand(tmp_path, "main", prior, tmp_path, 1)
    assert not list(tmp_path.iterdir())


def test_exact_panel_sizes_and_priority():
    assert len(panel.ORDER) == len(set(panel.ORDER)) and set(panel.ORDER) == set(COMMON)
    assert panel.ORDER[0] == "main"
    sums = [0, 0]
    for st in panel.ORDER:
        a, b = (panel.eligible(st, p, panel.MODEL) for p in ["balanced", "paper"])
        assert a == b[: len(a)]
        sums[0] += len(a)
        sums[1] += len(b)
    assert sums == [4998, 50990]


def test_study_filters_preserve_the_fixed_order_and_count_boundaries():
    assert panel.selection(None, None) == panel.ORDER
    assert panel.selection(["known", "main"], None) == ("main", "known")
    assert panel.selection(["support_predict"], 20) == ("support_predict",)
    for fields, n in [
        ([], None),
        (["low", "low"], None),
        (["gp"], None),
        (["prediction", "support_predict"], 10),
        (["low"], 10),
        (["prediction"], 6),
    ]:
        with pytest.raises(ValueError):
            panel.selection(fields, n)


def test_extension_limited_to_one_prediction_milestone(tmp_path, monkeypatch):
    commands = []
    identity = dict(step=80000)
    counts = dict(available=324, planned=9720)
    monkeypatch.setattr(panel, "paired", lambda *args: ({}, {}, counts))
    monkeypatch.setattr(panel.subprocess, "run", lambda args, **kw: commands.append(args))
    panel.expand(tmp_path, "support_predict", identity, tmp_path, 120, 10)
    assert len(commands) == 1
    cmd = commands[0]
    assert [cmd[cmd.index(k) + 1] for k in ("--reps", "--draws", "--max-cells")] == ["10", "64", "60000"]
    counts["available"] = 3240
    panel.expand(tmp_path, "support_predict", identity, tmp_path, 120, 10)
    assert len(commands) == 1


def test_final_header_and_row_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "eligible", lambda st, p, m: ["a"] if p == "balanced" else ["a", "b"])
    identity = dict(step=80000, weights="1234567890abcdef" * 4, tasks=1, cells=10, history=[])
    meta = dict(
        method="main-0",
        study="main",
        step=80000,
        config=cfg_at(80000),
        sha256=identity["weights"],
        tasks=1,
        cells=10,
        device="mlx",
        precision="bf16",
        full_schedule=True,
        draws=None,
        history=[],
    )

    def row(key, step=80000):
        return (
            json.dumps(dict(key=key, method="main-0", step=step, model=identity["weights"][:16])) + "\n"
        ).encode()

    panel.put(tmp_path / "results", "main", "main-0", meta, {"a": row("a")})

    def check():
        return panel.paired(tmp_path, 80000, "main", identity)

    assert check()[-1]["included"] == 1
    with pytest.raises(ValueError, match="7,200"):
        panel.collect(tmp_path, identity, tmp_path / "only-complete")
    panel.put(tmp_path / "main-grid", "main", "main-0", meta, {"a": row("a"), "b": row("b")})
    assert check()[-1]["included"] == 2
    path = tmp_path / "main-grid/main/main-0.jsonl"
    path.write_bytes(row("a") + row("b", 48811))
    with pytest.raises(ValueError, match="Mismatched model"):
        check()
    path.with_suffix(".meta.json").write_text(json.dumps(dict(meta, precision="fp32")))
    with pytest.raises(ValueError, match="settings differ"):
        check()
