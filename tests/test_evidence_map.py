"""Audit the common printed targets without requiring any project weights."""

import json

import pytest

from scripts.evidence_map import align, build
from scripts.release_status import agreement_by_schedule, verified_runs


def report(folder, title="0.754", state="partial"):
    folder.mkdir()
    (folder / "comparison.csv").write_text(
        "table,row,metric,statistic,kind,published,measured,status,available,expected,printed_match\n"
        f"1,main-0,auprc,estimate,performance,{title},0.75401,{state},720,7200,True\n"
        "1,main-0,auprc,lo,performance,0.740,0.736,partial,720,7200,False\n"
    )
    (folder / "markers.csv").write_text(
        "figure,panel,series,paper_x,paper_y,paper_lo,paper_hi,measured_x,measured_y,measured_lo,measured_hi,coverage\n"
        "1,main,main-0,A,0.89,0.87,0.90,A,0.743,,,partial\n"
    )
    (folder / "prose.csv").write_text(
        "source,quantity,published,measured,status\nAppendix,</script>,0.5,,missing\n"
    )
    return folder


def test_reference_order_and_safe_text(tmp_path):
    reports = {
        "output/report": report(tmp_path / "main"),
        "output/budget/report": report(tmp_path / "budget"),
    }
    rows = align(reports)
    assert len(rows) == 6
    assert rows[0]["adapted_printed_match"] == "True"
    assert rows[1]["original_printed_match"] == "False"
    assert rows[2]["adapted_x"] == rows[2]["published_x"] == "A"
    assert rows[3]["adapted_value"] == rows[4]["adapted_value"] == ""
    assert rows[3]["adapted_printed_match"] == ""
    assert build(reports, tmp_path / "out") == 6
    page = (tmp_path / "out/index.html").read_text()
    assert page.count("</script>") == 2 and r"\u003c/script>" in page
    reports["output/report"] = report(tmp_path / "changed", title="0.753")
    with pytest.raises(ValueError, match="Different reference"):
        align(reports)


def test_printed_values_and_scale_remain_separate():
    def item(label, measured, flag, status, metric="auprc"):
        return dict(
            table="2",
            row="pair",
            metric=metric,
            statistic=label,
            measured=measured,
            printed_match=flag,
            status=status,
            kind="performance",
        )

    data = [
        item("estimate", "0.75401", "True", "partial"),
        item("lo", "0.736", "False", "partial"),
        item("estimate", "2e-302", "True", "match", "p"),
        item("estimate", "not reached", "True", "reduced", "threshold"),
        item("hi", "", "", "missing", "threshold"),
    ]
    first, _, second, *rest = agreement_by_schedule(data, "test")
    assert first["table"] == "all" and second["table"] == 2
    assert first["observed"] == first["meets_point"] == 3
    assert first["observed_with_uncertainty"] == 2 and first["meets_with_uncertainty"] == 1
    assert first["original_scale"] == first["original_scale_match"] == 1
    assert all(r["requested"] == 0 for r in rest)
    data[0]["printed_match"] = "invalid"
    with pytest.raises(ValueError, match="Invalid printed"):
        list(agreement_by_schedule(data, "test"))


def test_compact_gp_is_a_separate_training_series(tmp_path):
    for profile, name, steps, ready in (
        ("budget", "models-budget.json", 5000, 5000),
        ("compact", "models-compact-gp.json", 100000, 1500),
    ):
        gp = dict(steps=steps, last=dict(step=ready, cells=100, tasks=10), schedule_verified=True)
        (tmp_path / name).write_text(json.dumps(dict(profile=profile, runs={"gp": gp})))
    assert [(r["profile"], r["step"], r["complete"]) for r in verified_runs(tmp_path)] == [
        ("budget", 5000, True),
        ("compact", 1500, False),
    ]


def test_long_runs_get_independent_columns_when_present(tmp_path):
    base = report(tmp_path / "adapted", state="reduced")
    compact = report(tmp_path / "compact", state="reduced")
    data = {"output/budget/report": base, "output/gp-compact": compact}
    first = align(data)[0]
    assert first["compact_gp_value"] == first["adapted_value"] == "0.75401"
    assert "compact_omega_value" not in first
    data["output/omega-compact"] = report(tmp_path / "compact2", state="reduced")
    first = align(data)[0]
    assert first["compact_omega_status"] == "reduced"
    assert first["compact_gp_n"] == first["compact_omega_n"] == "720"
    assert first["compact_omega_expected"] == "7200"
