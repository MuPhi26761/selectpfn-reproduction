"""Independent verification routines should reject damaged exports and false test statistics."""

import itertools
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.check_colab import verify, verify_log
from scripts.check_runs import plus_by_counting, ranking
from scripts.colab_segment import memory_gates
from scripts.rounding_audit import DifferenceRanges, integer_counts
from scripts.tie_sensitivity import tie_effect
from selectpfn.knockoffs import plus


def test_independent_threshold_and_rank_checks():
    r = np.random.default_rng(42)
    for count in (12, 30, 200):
        for offset in (0, 1.25):
            w = np.round(r.normal(offset, size=count), 1)
            truth = set(np.flatnonzero(r.random(count) < 0.4))
            truth.add(0)
            truth.discard(1)
            q = np.round(r.uniform(size=count), 1)
            actual = np.isin(np.arange(count), list(truth))
            measured = ranking(q, truth)
            np.testing.assert_allclose(
                measured, (average_precision_score(actual, q), roc_auc_score(actual, q)), atol=1e-14
            )
            for level in (10, 20):
                assert set(np.flatnonzero(plus(w, level / 100))) == plus_by_counting(w, level)


def test_tied_ap_matches_exact_permutation_average():
    q = [0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5]
    truth = {0, 1, 3}
    possible = []
    for a, b in itertools.product(itertools.permutations(range(3)), itertools.permutations(range(3, 7))):
        hits = np.array([i in truth for i in (*a, *b)])
        possible.append(np.mean((hits.cumsum() / np.arange(1, 8))[hits]))
    result = tie_effect(q, truth)
    assert result["random_order"] == pytest.approx(np.mean(possible))
    assert result["best"] == pytest.approx(max(possible))
    assert result["worst"] == pytest.approx(min(possible))
    assert result["ap"] == pytest.approx(average_precision_score([i in truth for i in range(7)], q))


def test_small_and_large_gpu_budgets():
    for width, depth in [(128, 6), (256, 8)]:
        a, b = memory_gates(width, depth, 16)
        c, d = memory_gates(width, depth, 40)
        assert 0 < a < b and a < c < d and b < d


def test_interrupted_archive_and_invalid_log(tmp_path: Path):
    p = tmp_path / "archive.zip"
    with ZipFile(p, "w") as archive:
        archive.writestr("paper/checkpoints/../../test", "")
    with pytest.raises(ValueError, match="Unexpected export"):
        verify(p, "paper", "main-0")
    item = dict(step=1, tasks=20, cells=100, seconds=0.1)
    with pytest.raises(ValueError, match="Invalid order"):
        verify_log([item, item], {"steps": 2})


def test_rounding_constraints():
    assert integer_counts("0.244", 540) == (132, 132)
    model = DifferenceRanges()
    model.add("one", (Decimal("0.3"), Decimal("0.7")))
    model.add("two", (Decimal("0.1"), Decimal("0.4")))
    model.add("one", (Decimal("0.05"), Decimal("0.10")), "two")
    assert model.close()["one"] == (Decimal("0.30"), Decimal("0.50"))
    model.add("one", (Decimal("0.6"), Decimal("1.0")))
    with pytest.raises(ValueError):
        model.close()


def test_cross_host_data_identity_and_differences():
    from scripts.compare_hosts import compare

    rec = dict(fingerprint="same", data_seed="1", indices=[1, 4], rmse=0.40, active=[1, 2], pip=[0.1, 0.2])
    left = {"a": rec, "b": rec, "c": rec, "d": rec}
    right = {
        "a": dict(rec, indices=[4, 1], rmse=0.415, pip=[0.05, 0.05]),
        "b": dict(rec, fingerprint="other"),
        "c": dict(rec, indices=[3, 4], rmse=0.39),
        "d": dict(rec, active=[1, 3]),
    }
    group, metrics, issues = compare("main", "lassonet", left, right, "local")
    assert group["comparable"] == 2
    assert group["train_mismatch"] == group["seed_or_design_mismatch"] == 1
    assert {x["case"] for x in issues} == {"b", "d"}
    m = {x["metric"]: x for x in metrics}
    assert m["indices"]["identical"] == 1
    assert m["rmse"]["mean_absolute_difference"] == pytest.approx(0.0125)
    assert m["rmse"]["mean_colab_minus_local"] == pytest.approx(0.0025)
    assert m["pip"]["largest_absolute_difference"] == pytest.approx(0.15)


def test_control_choice_by_coverage_only(tmp_path):
    import json

    from scripts.compare_hosts import host_report

    for source in ("local", "colab"):
        base = tmp_path / source / "main"
        base.mkdir(parents=True)
        for method in ("lassonet", "hsic", "main-0"):
            n = 1 + int(source == "colab" and method != "hsic")
            with (base / (method + ".jsonl")).open("w") as out:
                for k in range(n):
                    print(
                        json.dumps(dict(key=str(k), fingerprint=str(k), auprc=float(source == "local"))),
                        file=out,
                    )
    stats, _, _ = host_report(tmp_path / "local", tmp_path / "colab", tmp_path / "checks")
    assert {s["method"]: s["chosen"] for s in stats} == {"lassonet": "colab", "hsic": "local"}
