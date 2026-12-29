import json

import numpy as np
import pytest

from scripts import prediction_training as pt
from scripts.bilan import prediction_training
from scripts.budget_panel import put
from scripts.release_status import read


def build(step, n):
    digest = str(step).zfill(64)[::-1]
    method = pt.STAGES[step]
    header = dict(
        study=pt.STUDY,
        method=method,
        step=step,
        sha256=digest,
        draws=64,
        device="mlx",
        precision="bf16",
        packed=True,
        config=dict(seed=0, cells=350000 if step == 80000 else 16000),
        full_schedule=step == 80000,
    )
    records = {}
    for c in pt.grid(pt.STUDY, n):
        x = {4000: 2.0, 6000: 1.5, 80000: 0.9 if c.rep % 2 else 1.1}[step]
        if c.rep % 2 == 0 and step == 4000:
            x = 1.0
        row = dict(
            c.metadata(),
            step=step,
            method=method,
            model=digest[:16],
            draws=64,
            rmse=x,
            bma_rmse=x,
            ratio_noise=x / 2,
            active=[1, 2],
            fingerprint=c.key,
            test_fingerprint=c.key + "-test",
        )
        records[c.key] = (json.dumps(row) + "\n").encode()
    return header, records


@pytest.mark.parametrize("n", [30, 40, 50])
def test_training_replay_averages_repeats_before_dividing(tmp_path, monkeypatch, n):
    base, primary, extended, live, dest = (tmp_path / d for d in ("base", "final", "extended", "live", "out"))
    monkeypatch.setattr(pt, "audit", lambda path, verify_rounding: None)
    for step, folder in [(80000, primary), (4000, extended), (6000, live if n < 50 else extended)]:
        method = pt.STAGES[step]
        header, rows = build(step, 50)
        if step != 80000:
            put(base, pt.STUDY, method, header, {k: rows[k] for k in pt.keys(1)})
        if folder == live:
            rows = dict(list(rows.items())[: n * 144 + 143])
        put(folder, pt.STUDY, method, header, rows)
    assert pt.freeze(base, extended, live, dest) == n
    assert (dest / "prediction/large.jsonl").exists() == (n < 50)
    (status,) = pt.evaluate(primary, base, extended, dest, tmp_path)
    assert status["complete"] is (n == 50)
    assert status["cases"] == n * 144
    rows = read(tmp_path / pt.FILE)
    # Both reduced models have mean error 1.5 per setting despite different per-case errors.
    np.testing.assert_allclose([float(r["estimate"]) for r in rows], [2 / 3, 1, 2 / 3])
    assert [int(r["setting_wins"]) for r in rows] == [144, 0, 144]
    assert [int(r["case_wins"]) for r in rows] == [144 * n, 72 * n, 72 * n]
    assert "0,6667" in "\n".join(prediction_training(rows))
    with pytest.raises(ValueError, match="ratios"):
        prediction_training(rows[:2] + [dict(rows[-1], estimate="0.8")])
    with pytest.raises(ValueError, match="identities"):
        prediction_training(rows[:2] + [dict(rows[-1], first_weights="0" * 64)])


def test_training_comparison_checks_test_identity_and_noise():
    series = {}
    for step in pt.STAGES:
        header, raw = build(step, 30)
        series[step] = header["sha256"], raw
    rows = series[80000][1]
    key = next(iter(rows))
    original = json.loads(rows[key])
    for change in (dict(test_fingerprint="other"), dict(active=[1]), dict(ratio_noise=9.0)):
        rows[key] = json.dumps({**original, **change})
        with pytest.raises(ValueError, match="Unpaired prediction data"):
            pt.summarize(series, 30)
    rows[key] = json.dumps(dict(original, method="large"))
    with pytest.raises(ValueError, match="Different prediction protocol"):
        pt.summarize(series, 30)
    del rows[key]
    with pytest.raises(ValueError, match="missing Table 9"):
        pt.summarize(series, 30)


def test_training_extension_refuses_changed_initial_results(tmp_path):
    extended, base, live, dest = (tmp_path / d for d in ("ex", "base", "live", "dest"))
    pt_path = extended / "prediction/main-0.jsonl"
    pt_path.parent.mkdir(parents=True)
    pt_path.touch()
    header, data = build(6000, 30)
    put(live, pt.STUDY, "large", header, data)
    anchor = {k: data[k] for k in pt.keys(1)}
    anchor[next(iter(anchor))] = b" " + data[next(iter(anchor))]
    put(base, pt.STUDY, "large", header, anchor)
    with pytest.raises(ValueError, match="initial records"):
        pt.freeze(base, extended, live, dest)
    assert not dest.exists()
