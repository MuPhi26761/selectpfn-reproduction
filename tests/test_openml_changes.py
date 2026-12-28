from copy import deepcopy

import pytest

from scripts.bilan import openml_change
from scripts.openml_changes import SOURCES, contrast


def cases():
    return [
        dict(
            key=str(i),
            source="tecator",
            n=100,
            p=110,
            data_seed=str(i),
            active=[3, 5],
            fingerprint=f"train{i}",
            test_fingerprint=f"test{i}",
            auprc=v,
            rmse=v,
        )
        for i, v in enumerate([0.25, 0.75, 0.75])
    ]


def test_paired_contrast_uses_same_datasets_and_test_observations():
    earlier = cases()
    later = cases()
    later[0].update(auprc=0.5, rmse=1.0)
    later[-1].update(auprc=0.125, rmse=0.1875)
    summary = contrast(earlier, later, "known", "tecator", "auprc")
    assert summary["estimate"] == pytest.approx(-0.125)
    assert [summary[k] for k in ("decreases", "ties", "increases")] == [1, 1, 1]
    result = contrast(earlier, later, "response", "tecator", "rmse")
    assert result["estimate"] == pytest.approx(1.0)
    bad = deepcopy(later)
    bad[1]["test_fingerprint"] = "other"
    with pytest.raises(ValueError, match="Input mismatch"):
        contrast(earlier, bad, "response", "tecator", "rmse")
    bad = deepcopy(later)
    bad[0]["active"] = [5, 6]
    with pytest.raises(ValueError, match="Input mismatch"):
        contrast(earlier, bad, "known", "tecator", "auprc")
    later[0].update(auprc=1.1, rmse=0)
    with pytest.raises(ValueError, match="metric"):
        contrast(earlier, later, "response", "tecator", "rmse")
    with pytest.raises(ValueError, match="metric"):
        contrast(earlier, later, "known", "tecator", "auprc")


def test_readable_openml_checks_sources_and_aggregate():
    rows = []
    for src, n in {"all": 350, **SOURCES}.items():
        for metric in ("null_share", "rmse"):
            point = "1" if metric == "rmse" else "0"
            rows.append(
                dict(
                    study="response",
                    source=src,
                    metric=metric,
                    cases=str(n),
                    earlier="36662",
                    later="80000",
                    contrast="ratio" if metric == "rmse" else "difference",
                    decreases="0",
                    ties=str(n),
                    increases="0",
                    estimate=point,
                    lo=point,
                    hi=point,
                )
            )
    assert "RMSE finale / intermédiaire" in "\n".join(openml_change(rows))
    with pytest.raises(ValueError):
        openml_change(rows[:-1])
    rows[-1].update(decreases="1", ties="99")
    with pytest.raises(ValueError, match="totals"):
        openml_change(rows)
    rows[-1].update(decreases="0", ties="100", estimate="1.2", hi="1.5")
    with pytest.raises(ValueError, match="totals"):
        openml_change(rows)
