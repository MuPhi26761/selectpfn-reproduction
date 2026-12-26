"""Check source associations, missing data and censored thresholds in the printable comparison."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("reportlab")
from scripts import table_companion as tc


def targets():
    path = Path("reference/targets.csv")
    return [dict(r, measured="", display="") for r in tc.read(path)]


def put(dest, rows):
    with (dest / "comparison.csv").open("w", newline="") as out:
        f = csv.DictWriter(out, fieldnames=rows[0])
        f.writeheader()
        f.writerows(rows)


def test_missing_never_uses_published_number(tmp_path):
    rows = targets()
    put(tmp_path, rows[::-1])
    actual = tc.keyed_tables(tmp_path)
    assert len(actual) == 19
    assert len(actual[1]) == 15
    assert len(actual[17]) == 26
    assert len(actual[18]) == 18
    assert actual[1][0][1][1] == (tc.MISSING, "0.754 [0.748, 0.759]")
    assert all(
        a == tc.MISSING if b != tc.NA else a == tc.NA
        for group in actual.values()
        for _, cells in group
        for a, b in cells
    )


def test_duplicate_and_rewritten_target_rejected(tmp_path):
    rows = targets()
    rows[0]["published"] = "1"
    put(tmp_path, rows)
    with pytest.raises(ValueError, match="changed"):
        tc.keyed_tables(tmp_path)
    rows = targets()
    rows[-1] = rows[0]
    put(tmp_path, rows)
    with pytest.raises(ValueError, match="duplicated"):
        tc.keyed_tables(tmp_path)


def test_censoring_and_compound_values():
    assert tc.combine(dict(estimate="not reached", lo=tc.MISSING, hi=tc.MISSING)) == "not reached"
    assert tc.combine(dict(estimate="<56", lo=tc.MISSING, hi=tc.MISSING)) == "<56"
    assert tc.combine(dict(estimate="0.62", sd="0.02")) == "0.62 ± 0.02"
    assert tc.combine(dict(estimate="5", denominator="10")) == "5/10"
    assert tc.combine(dict(estimate="0.03", se="0.01")) == "0.03 (0.01)"
    assert tc.combine({}) == tc.NA
    r = dict(metric="holm", measured="0.0", display="0")
    assert tc.render_value(r) == "<1e-300"
    assert tc.render_value(dict(r, measured="1.2e-100")) == "1.2e-100"
