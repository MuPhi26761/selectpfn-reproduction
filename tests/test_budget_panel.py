"""Check that the budget analysis cannot silently substitute a different protocol."""

import json

import pytest

from scripts.budget_panel import counts, eligible, selected, specifications, validate_model
from scripts.budget_plan import schedule
from selectpfn.plan import profile_options
from selectpfn.train import config


def test_panel_targets():
    totals = {"model": 0, "control": 0}
    distinct = set()
    for role, job, task, use in specifications("balanced"):
        key = job["study"], job["method"]
        assert key not in distinct
        distinct.add(key)
        labels = eligible(task, use, job["method"])
        totals[role] += len(labels)
        assert len(set(labels)) == len(labels)
        if job["method"] == "tab_perm":
            assert len(labels) == 144
        if job["method"] == "tab_shap":
            assert len(labels) == 48
    assert totals == {"model": 28936, "control": 18906}
    assert len(distinct) == 86


def test_partial_incomplete_and_out_of_order(tmp_path):
    root = tmp_path / "main"
    root.mkdir()
    path = root / "lasso.jsonl"
    path.with_suffix(".meta.json").write_text(json.dumps(dict(study="main", method="lasso")))
    path.write_bytes(b'{"key":"b"}\n{"key":"a"}\n{"ke')
    _, rows = selected(tmp_path, "main", "lasso", ("a", "b", "x"))
    assert list(rows) == ["a", "b"]
    with pytest.raises(ValueError, match="Incomplete record"):
        selected(tmp_path, "main", "lasso", ("a", "b"), strict=True)
    path.write_bytes(b'{"key":"b"}\n{"key":"a"}\n')
    with pytest.raises(ValueError, match="Unexpected key"):
        selected(tmp_path, "main", "lasso", ("a",), strict=True)
    path.write_bytes(b'{"key":"a"}\n{"key":"a"}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        selected(tmp_path, "main", "lasso", ("a",))


@pytest.mark.parametrize("method", ["main-0", "gp-25k", "gp-100k", "knockoff"])
def test_compare_profile(method):
    job = next(r for r in schedule("budget") if r["method"] == method)
    model = job["model"]
    tasks, cells = counts(model, job["step"])
    meta = dict(
        config=config(model, **profile_options("budget", model)),
        method=method,
        study=job["study"],
        step=job["step"],
        tasks=tasks,
        cells=cells,
        sha256="a" * 64,
        full_schedule=False,
        draws=job["draws"] or None,
    )
    assert validate_model(job, meta, "a" * 64) == meta["sha256"]
    for change in (
        dict(config=config(model)),
        dict(tasks=tasks - 1),
        dict(full_schedule=True),
        dict(step=job["step"] + 1),
        dict(sha256="b" * 64),
        dict(draws=1),
        dict(config=config(model, **profile_options("short", model))),
    ):
        with pytest.raises(ValueError):
            validate_model(job, {**meta, **change}, "a" * 64)


def test_default_cli_preserves_predeclared_control_counts(capsys):
    from selectpfn.plan import main

    main(["--stage", "all", "--run", "all", "--profile", "budget", "--dry-run"])
    commands = capsys.readouterr().out.splitlines()
    neural = [x for x in commands if " --checkpoint " in x]
    assert len(neural) == 18
    assert all(" --panel balanced" in line for line in neural)
    for field, count in [
        ("--study main --methods tab_perm", 1),
        ("--study main --methods dart", 5),
        ("--study low --methods tab_shap", 1),
        ("--study support --methods ols", 5),
        ("--study prediction --methods tab_all", 1),
        ("--study response --methods tab_all", 10),
        ("selectpfn.numerics gp ", 500),
        ("selectpfn.numerics meta ", 1000),
    ]:
        selected_lines = [line for line in commands if field in line]
        assert len(selected_lines) == 1 and selected_lines[0].endswith("--reps " + str(count))
    assert sum("--study knockoff" in line and "--panel balanced" in line for line in commands) == 2


def test_paired_estimands_and_key_mismatch():
    from scripts.budget_analysis import comparison

    def obs(key, score, err, fp="same"):
        return dict(
            key=key,
            design="A",
            data_seed=key,
            auprc=score,
            rmse=err,
            fingerprint=fp,
            test_fingerprint="also the same",
        )

    a = [obs("k", 0.9, 4), obs("s", 0.4, 0.5)]
    b = [obs("s", 0.5, 1), obs("k", 0.4, 2), obs("x", 0.91, 3)]
    (effect,) = comparison("main", "m", "n", a, b, 100)
    assert effect["pairs"] == 2 and effect["estimate"] == pytest.approx(0.2)
    (ratio,) = comparison("response", "m", "n", a, b, 100)
    assert ratio["estimate"] == pytest.approx(1.0) and ratio["both_test_hashes"] == 2
    b[0]["fingerprint"] = "unequal"
    with pytest.raises(ValueError, match="Dataset mismatch"):
        list(comparison("main", "m", "n", a, b, 0))


def test_no_pooling_knockoff_constructions():
    from scripts.budget_analysis import groups

    cases = [dict(type=k, group=g) for k in ("exact", "second") for g in ("big", "small")]
    assert all(len(rows) == 1 for _, rows in groups("knockoff", cases))


def test_breakdown_keeps_empty_selections_and_all_shapes():
    from scripts.budget_analysis import estimates

    class Fixture:
        def get(self, study, method):
            return [
                dict(n=n, p=p, design="A", selected=k, auprc=0.3, tpr=k / 5, fdp=0)
                for n in (100, 300)
                for p in (50, 200, 500)
                for k in (0, 2)
            ]

    pair = dict(study="main", method="main-0", update=4000, complete=True, role="model")
    metrics = list(estimates(Fixture(), [pair], 50))
    parts = [r for r in metrics if r["group"].startswith("n=") and r["metric"] == "no_selection"]
    assert len(parts) == 6 and sum(r["cases"] for r in parts) == 12
    assert all(r["estimate"] == 0.5 for r in parts)
    assert all(r["estimate"] == 1 for r in metrics if r["metric"] == "selected")


def test_response_replay_requires_one_complete_equivalent_method(tmp_path):
    from scripts.budget_panel import verified_response_rerun

    folder = tmp_path / "response"
    folder.mkdir()
    spec = dict(study="response", method="tab_all", ensemble=8)
    (folder / "tab_all.meta.json").write_text(json.dumps(spec))
    desired = ("a", "b")
    baseline = {k: dict(key=k, method_seed=k, ensemble=8, rmse=0.72, seconds=10) for k in desired}
    original = {k: json.dumps(row) for k, row in baseline.items()}
    repeated = [dict(row, seconds=11, test_fingerprint=k + "-test") for k, row in baseline.items()]

    def replay(entries):
        (folder / "tab_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in entries))
        return verified_response_rerun(spec, original, tmp_path, desired)

    assert replay(repeated[:1]) == (original, 0)
    rows, count = replay(repeated)
    assert count == 2 and json.loads(rows["b"]) == repeated[1]
    for edit in (dict(rmse=0.73), dict(method_seed="x"), dict(test_fingerprint=None)):
        with pytest.raises(ValueError):
            replay([dict(repeated[0], **edit), repeated[1]])


def test_holm_requires_all_keys_in_reduced_family(tmp_path):
    from selectpfn.aggregate import PAIRS, Ledger
    from selectpfn.data import grid

    ledger = Ledger(tmp_path, draws=3, family_panel="balanced")
    for method in {m for pair in PAIRS[20] for m in pair}:
        ledger.data["low", method] = [
            dict(key=c.key, auprc=0.5, fingerprint=c.key)
            for c in grid("low", 1 if method == "tab_shap" else 5)
        ]
    ledger.deltas()
    adjusted = {k: v for k, v in ledger.entries.items() if k[2] == "holm"}
    assert len(adjusted) == 8
    assert all(v["coverage"] == "partial" for v in adjusted.values())
    assert adjusted[20, "large-vs-tab_shap", "holm", "estimate"]["n"] == 48
    ledger.entries.clear()
    ledger.family_panel = None
    ledger.deltas()
    assert not any(k[2] == "holm" for k in ledger.entries)
    ledger.family_panel = "balanced"
    ledger.data["low", "tab_shap"][0]["key"] = "unknown"
    ledger.deltas()
    assert not any(k[2] == "holm" for k in ledger.entries)


def test_share_unreduced_numerical_records(tmp_path):
    from scripts.budget_panel import shared_numerics

    folder = tmp_path / "numerics"
    folder.mkdir()
    out = tmp_path / "copy"
    path = folder / "openml.jsonl"
    path.write_text('{"key":"0"}\n')
    assert shared_numerics(tmp_path, out) == {}
    with pytest.raises(ValueError, match="complete"):
        shared_numerics(tmp_path)
    path.write_text("".join(json.dumps(dict(key=str(i))) + "\n" for i in range(4)))
    src = shared_numerics(tmp_path, out)
    assert shared_numerics(out) == src and src["openml"]["records"] == 4
    path.write_text(path.read_text() + '{"key":"1"}\n')
    with pytest.raises(ValueError, match="Invalid key"):
        shared_numerics(tmp_path)
