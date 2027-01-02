import csv
from collections import Counter
from pathlib import Path

import pytest

from scripts.standard_scope import interval_summary, note, requirement, scope
from selectpfn.aggregate import PAIRS


def test_standard_interval_diagnostics_separate_direction_from_rounding():
    cases = [
        (15, "main-0-vs-dart", "delta", "disjoint", False, False),
        (20, "main-0-vs-linear", "delta", "overlap", True, False),
        (16, "C", "main-0", "rounding dependent", False, False),
        (1, "main-0", "auprc", "overlap", True, True),
        (5, "main-0", "auprc", "overlap", True, True),
        (20, "main-0-vs-tab_shap", "delta", "overlap", False, False),
    ]
    rows, intervals = [], []
    for t, name, key, relation, point, match in cases:
        rows.append(dict(table=t, row=name, metric=key, result_complete="tab_shap" not in name))
        intervals.append(
            dict(
                table=str(t),
                row=name,
                metric=key,
                estimate_match=point,
                triple_match=match,
                interval_relation=relation,
                paper="0.05",
                measured=0.1 if not point else 0.05,
            )
        )
    intervals.append(dict(intervals[0], row="large-vs-dart"))
    assert interval_summary(rows, intervals) == dict(
        count=5,
        overlap=3,
        disjoint=1,
        rounding=1,
        points=3,
        triples=2,
        pairs=2,
        paired_positive=2,
        paired_overlap=1,
        paired_separate=1,
    )
    with pytest.raises(ValueError, match="repeated"):
        interval_summary(rows, [*intervals, intervals[0]])
    with pytest.raises(ValueError, match="Inconsistent"):
        interval_summary(rows, [dict(intervals[0], triple_match=True)])
    assert interval_summary(rows, [])["count"] == 0


def default_jobs():
    jobs = []
    for study, table, extra in [
        ("main", 15, ("tab_perm",)),
        ("low", 20, ("tab_shap",)),
        ("response", 0, ()),
        ("prediction", 0, ("tab_all",)),
    ]:
        methods = {m for pair in PAIRS[table] for m in pair} if table else {"tab_all", "main-0"}
        for m in methods:
            full = m not in (*extra, "large", "main-0")
            jobs.append(
                dict(
                    study=study,
                    method=m,
                    records="10" if full else "0",
                    expected="10",
                    status="complete" if full else "missing",
                    required_step="",
                    observed_step="",
                )
            )
    return jobs


def test_standard_focal_rows_and_grouped_endpoints():
    with (Path(__file__).resolve().parents[1] / "reference/targets.csv").open() as source:
        metrics = [
            dict(table=int(r["table"]), row=r["row"], metric=r["metric"], complete=False, all_match=False)
            for r in csv.DictReader(source)
            if r["statistic"] == "estimate" and r["metric"] != "count"
        ]
    items = scope(metrics, default_jobs())
    assert {r["table"] for r in items} == set(range(1, 21)) - {2, 7, 10, 14}
    assert Counter((r["requirement"], r["reference_complete"]) for r in items) == {
        ("standard", True): 174,
        ("paired", True): 31,
        ("paired", False): 8,
        ("family", False): 17,
    }
    assert len({(r["table"], r["row"], r["metric"]) for r in items}) == 230
    assert "205 metrics" in "\n".join(note(items, default_jobs(), 848))
    for row in items:
        row["result_complete"] = row["reference_complete"]
    finished = [dict(method="main-0", status="complete", expected=10) for _ in range(9)]
    lines = "\n".join(note(items, finished, 848))
    assert "25 metrics" in lines and "8 metrics still depend" in lines
    assert "17 Holm-adjusted values" in lines and "once the corresponding" not in lines


def test_standard_compares_like_with_like():
    assert requirement(2, "large-vs-main-0", "delta") is None
    assert requirement(15, "main-0-vs-lasso", "holm") == ("family", "main", "")
    assert requirement(9, "main-0", "mpm_oracle") == ("standard", "", "")
    assert requirement(9, "main-0", "bma_tab") == ("paired", "prediction", "tab_all")
    assert requirement(13, "main-0", "tab_ratio") == ("paired", "response", "tab_all")
    with pytest.raises(ValueError):
        requirement(20, "main-0-vs-rf", "delta")
    m = dict(table=20, row="main-0-vs-tab_shap", metric="delta", complete=True, all_match=False)
    jobs = default_jobs()
    with pytest.raises(ValueError):
        scope([m], jobs)
    study = next(j for j in jobs if j["method"] == "tab_shap")
    study.update(status="complete")
    with pytest.raises(ValueError):
        scope([m], jobs)
    study.update(records="10")
    assert scope([m], jobs)[0]["reference_complete"]
    with pytest.raises(ValueError):
        scope([m], jobs + jobs[:1])
