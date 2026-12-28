"""The overview must distinguish the size of the test set from training duration."""

import pytest


def fixture():
    points = {
        4000: dict(cases="720", estimate="0.5123"),
        48067: dict(cases="720", estimate="0.6467"),
        80000: dict(cases="720", estimate="0.7123"),
    }
    intervals = [
        dict(metric="auprc", method="main-0", step="4000", cases="7200", final="False", estimate="0.5345"),
        dict(
            metric="auprc",
            method="paper-80000",
            step="80000",
            cases="7200",
            final="True",
            estimate="0.7234",
            lo="0.711",
            hi="0.744",
            draws="2000",
        ),
    ]
    primary = {
        (1, "main-0", "auprc", field): dict(
            coverage="complete",
            reduced="False",
            measured=intervals[1][field],
            available="7200",
            published="0.754",
        )
        for field in ("estimate", "lo", "hi")
    }
    return points, intervals, primary


def test_summary_uses_largest_verified_sample():
    pytest.importorskip("pymupdf")
    pytest.importorskip("reportlab")
    from scripts.research_report import main_finding

    points, intervals, primary = fixture()
    full = main_finding(points, intervals, primary)
    assert "7,200" in full and "0.7234" in full and "0.5345" in full and "0.7123" not in full
    before = main_finding(points, intervals[:1], primary)
    assert "720 simulated" in before and "0.7123" in before and "0.7234" not in before
    del points[80000]
    assert "intermediate" in main_finding(points, intervals[:1], primary)


def test_overview_rejects_mixed_samples_and_conflicting_ledger():
    pytest.importorskip("pymupdf")
    pytest.importorskip("reportlab")
    from scripts.research_report import main_finding

    points, intervals, primary = fixture()
    for edit in (dict(final="False"), dict(cases="720"), dict(lo="0.714")):
        with pytest.raises(ValueError):
            main_finding(points, [intervals[0], dict(intervals[1], **edit)], primary)
    points[80000]["cases"] = "144"
    with pytest.raises(ValueError):
        main_finding(points, [], primary)
