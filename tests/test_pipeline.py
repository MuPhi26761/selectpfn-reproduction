"""Restart, provenance, table aggregation and stage-coverage tests."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from selectpfn import bench, evaluate
from selectpfn.aggregate import Ledger
from selectpfn.data import Case
from selectpfn.plan import configs, make_jobs
from selectpfn.prior import batch_spec
from selectpfn.report import build, printed
from selectpfn.sensitivity import single, stack_weights
from selectpfn.statistics import gp_comparison
from selectpfn.train import REGISTRY, config, phase, schedule, train


@pytest.fixture(autouse=True)
def unit_runtime(monkeypatch):
    # All temporary training jobs in these tests have at most 5 tiny CPU updates.
    torch.set_num_threads(1)
    monkeypatch.setattr("selectpfn.power.low_battery", lambda: False)


def tiny(name="main-0"):
    return config(
        name, width=16, layers=1, heads=2, cells=1200, steps=5, max_p=15, max_rows=60, max_tasks=3
    )


def read(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def test_resume_same_updates(tmp_path):
    cfg = tiny()
    opts = dict(device="cpu", workers=0, micro_cells=400, save_every=2, log_every=1, checkpoint_cells=500)
    a = read(train(cfg, tmp_path / "uninterrupted", **opts))
    path = train(cfg, tmp_path / "resume", stop_after=2, **opts)
    assert read(path)["step"] == 2
    with path.with_name("training.jsonl").open("a") as out:
        out.write('{"step":3}\n{"partial":')
    b = read(train(cfg, path.parent, **opts))
    assert a["tasks"] == b["tasks"] and a["cells"] == b["cells"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k])
    for key, group in a["optimizer"]["state"].items():
        for k in group:
            assert torch.equal(group[k], b["optimizer"]["state"][key][k])
    records = list(bench.parts(path.with_name("training.jsonl")))
    assert [r["step"] for r in records] == [1, 2, 3, 4, 5]
    assert path.with_name("interrupted.log").is_file()
    with pytest.raises(ValueError):
        train({**cfg, "cells": 800}, path.parent, **opts)


def test_plan_registry():
    assert len(REGISTRY) == 17
    assert sum(c["steps"] for c in configs("paper")) == 1040000
    assert sum(c["name"].startswith("omega-") for c in configs("paper")) == 9
    for cfg in configs("paper"):
        assert cfg["cells"] == 350000
        for step in (0, cfg["steps"] // 3, 2 * cfg["steps"] // 3, cfg["steps"] - 1):
            t, n, p, bs = batch_spec(step, cfg)
            assert n < t and bs >= 1
            if cfg["name"] != "gp" and cfg["prior"]["kind"] != "gp":
                assert p <= (50, 200, 500)[(3 * step) // cfg["steps"]]
    g = config("gp")
    assert phase(g, 24999) == (24999, 25000) and phase(g, 25000) == (0, 75000)
    assert np.isclose(schedule(g, 25000), 3e-4 / 1500)
    args = argparse.Namespace(
        profile="paper",
        run="all",
        stage="all",
        work="tmp",
        shard=0,
        shards=1,
        device="cpu",
        workers=2,
        save_every=250,
        log_every=25,
        precision="auto",
        micro_cells=40000,
        checkpoint_cells=75000,
        stop_after=0,
        study="auto",
        methods="auto",
        jobs=1,
    )
    jobs = list(make_jobs(args))
    assert len([j for j in jobs if j.module == "train"]) == 17
    assert len([j for j in jobs if j.module == "evaluate"]) == 20
    assert jobs[-1].module == "report"
    assert {j.args[0] for j in jobs if j.module == "numerics"} == {
        "gp",
        "gpard",
        "dart",
        "toy",
        "meta",
        "audit",
        "moments",
        "openml",
    }


def test_recover_tail_and_sharding(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text('{"a":1}\n{"x":')
    bench.recover(a)
    assert list(bench.parts(a)) == [{"a": 1}]
    a.write_text('{"a":1}')
    bench.recover(a)
    assert a.read_bytes().endswith(b"\n")
    for j in range(2):
        bench.run("support", "ols", limit=4, root=tmp_path, shard=j, shards=2)
        bench.run("support", "ols", limit=4, root=tmp_path, shard=j, shards=2)
    result = Ledger(tmp_path, draws=10)
    assert len(result.get("support", "ols")) == 8
    src = next((tmp_path / "support").glob("ols.*.jsonl"))
    shutil.copyfile(src, src.with_name("ols.duplicate.jsonl"))
    with pytest.raises(ValueError, match="Incompatible"):
        Ledger(tmp_path)
    shutil.copyfile(src.with_suffix(".meta.json"), src.with_name("ols.duplicate.meta.json"))
    with pytest.raises(ValueError, match="Duplicated"):
        Ledger(tmp_path)


def test_prediction_pairing_and_provenance(tmp_path):
    cfg = tiny()
    model = train(cfg, tmp_path / "ckpt", "cpu", stop_after=2)
    opts = dict(
        study="main,support,prediction,support_predict",
        checkpoint=model,
        root=tmp_path,
        device="cpu",
        limit=1,
        draws=3,
    )
    evaluate.run(**opts)
    evaluate.run(**opts)
    data = Ledger(tmp_path, draws=20).calculate()
    assert data.get("support", "main-0")[0]["reuse"] == "main"
    assert data.get("support_predict", "main-0")[0]["reuse"] == "prediction"
    cached = next(bench.parts(tmp_path / "prediction" / "main-0.jsonl"))
    assert cached["selection_reuse"] == "main" and cached["test_fingerprint"]
    evaluate.run(**{**opts, "study": "prediction", "root": tmp_path / "independent"})
    ref = next(bench.parts(tmp_path / "independent" / "prediction" / "main-0.jsonl"))
    for metric in ("q", "bma_rmse", "mpm_rmse", "oracle_rmse", "crps", "test_fingerprint"):
        assert ref[metric] == cached[metric]
    from selectpfn.statistics import paired

    with pytest.raises(ValueError, match="Test rows differ"):
        list(paired([cached], [{**ref, "test_fingerprint": "wrong"}]))
    assert data.entries[9, "main-0", "crps", "estimate"]["coverage"] == "partial"
    assert data.entries[9, "main-0", "crps", "estimate"]["reduced"]
    train(cfg, tmp_path / "ckpt", "cpu", stop_after=4)
    with pytest.raises(ValueError, match="Conflicting"):
        evaluate.run(**opts)


def test_inline_precision():
    assert printed("0.512", 0.51249)[1]
    assert not printed("0.512", 0.5126)[1]
    assert printed("1.2e-183", 1.24e-183)[1]
    assert printed("<1e-300", 0.0)[1]
    assert not printed("<1e-300", 1e-300)[1]
    assert printed("not reached", "not reached")[1]
    assert printed("<56", "<56")[1]
    assert not printed("0.75", None)[1]


def test_no_results_means_no_matches(tmp_path):
    ref = Path("reference")
    if not ref.is_dir():
        pytest.skip("No reference ledger")
    summary = build(root=tmp_path / "empty", out=tmp_path / "report", draws=20, figures=False)
    assert summary["statuses"] == {"missing": 1465}
    assert summary["entries"] == 1465
    with (tmp_path / "report/comparison.csv").open(newline="") as fp:
        assert all(not row["measured"] and row["coverage"] == "missing" for row in csv.DictReader(fp))


def test_exact_prediction_as_own_reference():
    ref = [
        dict(key="1", pip=[0.01, 0.44, 0.92], log_pred=[-1.0, -2.0], active=[2]),
        dict(key="2", pip=[0.1, 0.29, 0.80], log_pred=[-1.1, -0.8], active=[2]),
    ]
    obs = [dict(**r, mask=[False, False, True]) for r in ref]
    v, extra = gp_comparison(ref, obs, "gp-large")
    assert v["nll_gap"] == v["mae"] == [0.0, 0.0]
    assert v["agreement"] == v["randomized"] == [1.0, 1.0]
    assert v["unambiguous"] == [1.0] and extra["regret"] == 0.0


def test_ols_sensitivity_primary_is_invariant():
    c = Case("D", 100, 50, 0.5, 5, 0)
    original = bench.evaluate((c, ["ols"], {}))[0]
    new = single(c, stack_weights(4))
    np.testing.assert_allclose(original["ratio_noise"], new["ratios"][0], rtol=1.0e-12)
