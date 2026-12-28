import json

import pytest

from scripts.bilan import response_overview
from scripts.budget_panel import put
from scripts.response_identity import baseline, check


def test_response_digest_replay_only_for_historical_cases(tmp_path):
    root = tmp_path / "source"
    header = dict(study="response", method="tab_all", options={}, ensemble=8)
    a = dict(key="a", fingerprint="train1", method="tab_all", ensemble=8, rmse=1.5, seconds=0.1)
    b = dict(a, key="b", fingerprint="train2", test_fingerprint="held2")

    def write(folder, *rows):
        put(
            folder,
            "response",
            "tab_all",
            header,
            {r["key"]: (json.dumps(r) + "\n").encode() for r in rows},
        )

    cases = {k: {"key": k} for k in ("a", "b")}
    write(root, a, b)
    rerun = dict(a, test_fingerprint="held1", seconds=14)
    write(tmp_path / "ok", rerun)
    results, historical = baseline(root, tmp_path / "ok", cases)
    assert historical == {"a"}
    assert results == {"a": rerun, "b": b}
    for edit in [{"rmse": 1.50001}, {"fingerprint": "other"}, {"test_fingerprint": ""}]:
        folder = tmp_path / next(iter(edit))
        write(folder, dict(rerun, **edit))
        with pytest.raises(ValueError):
            baseline(root, folder, cases)
    with pytest.raises(ValueError):
        baseline(root, tmp_path / "absent", cases)


def test_response_requires_test_identity_selection_and_correct_loss():
    d = dict(key="task", fingerprint="fit", test_fingerprint="test", p=2)
    ctrl = dict(d, n=100, source="test", columns=4, data_seed="3", rmse=1.5)
    row = dict(
        ctrl,
        rmse=3,
        bma_rmse=3,
        draws=64,
        q=[0.6, 0.5, 0.4, 1],
        indices=[0, 3],
        selected=2,
        nulls=1,
        null_share=0.5,
    )
    assert check(row, ctrl, d) == 2
    for edit in [
        dict(draws=2),
        dict(test_fingerprint="other"),
        dict(indices=[0, 1, 3]),
        dict(null_share=0),
        dict(bma_rmse=3.1),
        dict(q=[0, 0, float("nan"), 1]),
    ]:
        with pytest.raises(ValueError):
            check(dict(row, **edit), ctrl, d)
    with pytest.raises(ValueError):
        check(row, ctrl, dict(d, test_fingerprint="other"))


def test_real_data_overview_verifies_four_source_denominators():
    rows = []
    for name, n in zip(
        ("all", "superconduct", "us_crime", "tecator", "topo_2_1"), (350, 100, 100, 50, 100), strict=True
    ):
        rows.append(
            dict(
                step="4000",
                source=name,
                model="main-0",
                cases=n,
                empty=0,
                selected=1.0,
                estimate=1.25,
                lo=1.0,
                hi=1.5,
                nulls=0,
                null_share=0,
                historical_rechecks=n // 2,
                lower_rmse=n // 5,
                tied_rmse=0,
            )
        )
    assert "70 / 350" in "\n".join(response_overview(rows, []))
    for sample in (
        rows[:4],
        rows + [rows[1]],
        rows[:-1] + [dict(rows[-1], empty=3)],
        rows[:-1] + [dict(rows[-1], estimate=1.24)],
    ):
        with pytest.raises(ValueError):
            response_overview(sample, [])
