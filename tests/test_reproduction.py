"""Independent reconstruction, numerical identities and portable suite validation."""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.check_studies import inspect_paths
from scripts.design_contributions import project
from scripts.fast_eval import faster_draws, locate
from scripts.run_studies import jobs
from scripts.theory_checks import average_case, finite_regression, threshold_examples
from selectpfn.inference import Distribution
from selectpfn.model import ModelConfig


def test_reproduction_identity():
    finite = finite_regression()
    assert abs(finite["forecast_risk"] - finite["bayes_risk"] - finite["regret"]) < 1e-13
    assert (
        finite["regret"]
        < finite["twice_margin_restricted_mae"]
        < finite["twice_mae"]
        < finite["sqrt_twice_kl"]
    )
    assert finite["conditional_error"] < 1e-13
    assert finite["posterior_mixture_error"] < 1e-13


def test_transfer_and_threshold_example():
    r = average_case()
    assert r[-1]["fixed_truth_disagreement"] > r[0]["fixed_truth_disagreement"]
    assert r[0]["average_kl"] > r[-1]["average_kl"]
    for row in threshold_examples():
        assert abs(row["integer_ratio"] - row["limiting_ratio"]) <= 1 / row["log_inverse_mass"]


def test_maximum_interval():
    ranges = {k: (Decimal(".1"), Decimal(".4")) for k in "ABCD"}
    assert project(ranges, ".1125", ".125", "D") == (Decimal(".10"), Decimal(".20"))
    with pytest.raises(ValueError):
        project(ranges, ".01", ".02", "ABC")


def test_mixed_schedules_in_snapshot(tmp_path):
    with ZipFile(tmp_path / "sources.zip", "w") as z:
        z.writestr("short/results/low/main-0.jsonl", json.dumps(dict(key="0")))
        z.writestr("short/checkpoints/main-0/model-4000.pt", b"fake")
        inspect_paths(z, "short")
        with pytest.raises(ValueError):
            inspect_paths(z, "paper")
        z.writestr("short/checkpoints/main-0/model-80000.pt", b"fake")
        with pytest.raises(ValueError):
            inspect_paths(z, "short")


def test_study_preview(tmp_path):
    a = SimpleNamespace(
        work=tmp_path,
        models="main-0,gp",
        stage="all",
        profile="paper",
        device="cuda",
        studies="auto",
        workers=3,
        micro_cells=380000,
        auto_memory=True,
        checkpoint_cells=65000,
        save_every=250,
        dry_run=True,
        limit=0,
        precision="bf16",
        max_cells=240000,
        fast_draws=True,
    )
    records = list(jobs(a))
    assert [r[0] for r in records] == [
        "train/main-0",
        "train/gp",
        "evaluate/main-0/80000",
        "evaluate/gp/25000",
        "evaluate/gp/100000",
    ]
    assert all(r[1][0].name == "colab_segment.py" for r in records[:2])
    assert all(r[1][0].name == "fast_eval.py" for r in records[2:])
    a.stage = "pipeline"
    queue = list(jobs(a))
    assert [r[0] for r in queue] == [
        "train/main-0/80000",
        "evaluate/main-0/80000",
        "train/gp/25000",
        "evaluate/gp/25000",
        "train/gp/100000",
        "evaluate/gp/100000",
    ]
    assert [r[1][-2:] for r in queue[::2]] == [
        ["--stop-after", 80000],
        ["--stop-after", 25000],
        ["--stop-after", 100000],
    ]
    assert [r[1] for r in queue[1::2]] == [r[1] for r in records[2:]]
    a.stage = "ranking"
    assert [r[0] for r in jobs(a)] == ["evaluate/main-0/80000"]
    a.studies = "typo"
    with pytest.raises(ValueError):
        list(jobs(a))


def test_pipeline_resumes_between_gp_phases(tmp_path):
    a = SimpleNamespace(
        work=tmp_path,
        models="gp",
        stage="pipeline",
        profile="paper",
        device="cuda",
        studies="auto",
        workers=1,
        micro_cells=320000,
        auto_memory=False,
        checkpoint_cells=48000,
        save_every=20,
        dry_run=False,
        limit=0,
        precision="bf16",
        max_cells=240000,
        fast_draws=False,
    )
    dest = tmp_path / "paper" / "checkpoints" / "gp"
    dest.mkdir(parents=True)
    assert [key for key, cmd in jobs(a)] == ["train/gp/25000"]
    (dest / "model-25000.pt").touch()
    with pytest.raises(ValueError, match="Missing configuration"):
        list(jobs(a))
    from selectpfn.train import config

    (dest / "config.json").write_text(json.dumps(config("gp")))
    with pytest.raises(ValueError, match="Missing optimizer"):
        list(jobs(a))
    (dest / "latest.pt").touch()
    expected = ["evaluate/gp/25000", "train/gp/100000"]
    assert [key for key, cmd in jobs(a)] == expected
    seq = jobs(a)
    assert [next(seq)[0], next(seq)[0]] == expected
    (dest / "model-100000.pt").touch()
    assert [key for key, cmd in seq] == ["evaluate/gp/100000"]
    (dest / "latest.pt").unlink()
    assert [key for key, cmd in jobs(a)] == ["evaluate/gp/25000", "evaluate/gp/100000"]


def test_draws_boundaries_and_rng():
    p = np.asarray([[0.0, 0.0, 1.0], [0.25, 0.25, 0.5], [1.0, 0.0, 0.0], [0.1, 0.2, 0.7]])
    u = np.array([0.2, 0.5, 1.0, 0.30000000000000004])
    assert np.array_equal(locate(p, u), np.array([2, 1, 0, 1]))
    with pytest.raises(ValueError):
        locate(p, u[1:])
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    dist = Distribution(p, ModelConfig(bins=3), 1.2, 3.0)
    expected = [dist.draw(a) for _ in range(13)]
    with faster_draws():
        actual = [dist.draw(b) for _ in range(13)]
    assert np.array_equal(expected, actual) and a.bit_generator.state == b.bit_generator.state
