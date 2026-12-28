"""Guard the comparison between reduced training and full-batch checkpoints."""

import numpy as np
import pytest

from scripts.learning_curve import cfg_at, check_header, match_cases, paired_rows


def test_exact_support_uses_the_thresholded_set_and_complete_cells():
    from itertools import product

    from scripts.learning_curve import recovery_cases

    rows = [
        dict(
            n=800,
            design="C",
            p=p,
            rho=rho,
            snr=snr,
            rep=i,
            q=[0.6] * 6 + [0.5] * (p - 6),
            active=[1, 0, 3, 5, 2, 4],
            indices=list(range(6)),
            exact=1,
            fnr=0.0,
            fpr=0.0,
        )
        for p, rho, snr, i in product((50, 200, 500), (0.0, 0.5, 0.8), (1, 5), range(5))
    ]
    assert len(recovery_cases([*rows, dict(n=300, design="C")])) == 90
    with pytest.raises(ValueError, match="Incomplete"):
        recovery_cases([*rows[1:], rows[-1]])
    rows[0]["q"][6] = 0.50001
    with pytest.raises(ValueError, match="Inconsistent"):
        recovery_cases(rows)
    rows[0].update(indices=list(range(7)), exact=0, fpr=1 / 44)
    assert sum(r["exact"] for r in recovery_cases(rows)) == 89
    rows[0]["q"][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        recovery_cases(rows)


def test_sweep_conditions_verify_pair_from_the_actual_column_order():
    from scripts.learning_curve import groups

    q = [0.0] * 50
    q[31], q[8] = 0.5, 0.51
    rows = [
        dict(design="C", p=50, rho=0, n=n, snr=snr, rep=i, q=q, active=[1, 0, 31, 8, 6, 12], hit34=0.5)
        for n, snr in [(800, 5), (1000, 20), (1000, 5)]
        for i in range(20)
    ]
    assert list(dict(groups("sweep", rows))) == ["all"]
    actual = dict(groups("sweep", rows, sweep_cells=True))
    assert {k: len(v) for k, v in actual.items()} == {"all": 60, "n=800,snr=5": 20, "n=1000,snr=20": 20}
    with pytest.raises(ValueError, match="Incomplete"):
        list(groups("sweep", rows[1:], sweep_cells=True))
    rows[0]["hit34"] = 1.0
    with pytest.raises(ValueError, match="Inconsistent interaction"):
        list(groups("sweep", rows, sweep_cells=True))


def test_held_rows_and_real_response_without_ground_truth():
    r = dict(key="k", n=100, p=25, data_seed="42", fingerprint="abc", test_fingerprint="def")
    match_cases("response", [r], [r])
    with pytest.raises(ValueError, match="Input mismatch"):
        match_cases("response", [r], [dict(r, test_fingerprint="x")])
    with pytest.raises(ValueError, match="Input mismatch"):
        match_cases("main", [r], [r])
    labeled = dict(r, active=[2])
    match_cases("support_predict", [labeled], [labeled])
    with pytest.raises(ValueError, match="Input mismatch"):
        match_cases("support_predict", [labeled], [dict(labeled, active=[3])])


def test_calibration_metadata():
    row = dict(key="40", n=100, p=22, active=[], snr=3.4, dep="ar1", family="additive")
    match_cases("calibration", [row], [dict(row, q=[0] * 22)])
    with pytest.raises(ValueError):
        match_cases("calibration", [row], [dict(row, snr=3.5)])


def test_effect_and_coupled_draws():
    x = np.array([0.15, 0.3, 0.21, 0.56])
    z = np.array([1.0, 3.0, 4.0, 5.0])

    def values(d):
        return dict(auprc=(np.mean(x + d), x + d), rmse=(np.exp(np.log(z * (1 + d)).mean()), z * (1 + d)))

    by_update = {4000: values(0), 7698: values(0.05), 21543: values(0.1), 48067: values(0.2)}
    rows = list(paired_rows("main", "all", by_update, 100))
    assert len(rows) == 8
    assert {(r["step"], r["baseline"]) for r in rows} == {
        (7698, 4000),
        (21543, 4000),
        (21543, 7698),
        (48067, 4000),
    }
    for r in rows:
        assert r["lo"] == pytest.approx(r["hi"])
        if r["step"] == 48067:
            assert r["estimate"] == pytest.approx(0.2 if r["metric"] == "auprc" else 1.2)


def test_checkpoint_settings():
    identity = {"weights": "a" * 64, "history": [], "tasks": 12, "cells": 130}
    spec = dict(
        sha256="a" * 64,
        step=36662,
        method="main-0",
        study="prediction",
        tasks=12,
        cells=130,
        config=cfg_at(36662),
        precision="bf16",
        device="mlx",
        history=[],
        draws=64,
        full_schedule=False,
        packed=True,
    )
    check_header(spec, 36662, "prediction", identity)
    for field, value in (
        ("step", 48067),
        ("draws", 12),
        ("device", "cuda"),
        ("config", cfg_at(4000)),
        ("precision", "fp32"),
        ("history", [1]),
        ("packed", False),
        ("full_schedule", True),
    ):
        with pytest.raises(ValueError):
            check_header({**spec, field: value}, 36662, "prediction", identity)

    with pytest.raises(ValueError):
        cfg_at(5000)
