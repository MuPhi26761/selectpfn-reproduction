from itertools import product

import pytest

from scripts.prediction_groups import GRID, groups


def test_repeated_settings_are_partitioned_without_reweighting():
    model = dict(step="80000", model="main-0", sha256="d" * 64, replicates="5")
    raw = [
        dict(
            model,
            **dict(zip(GRID, config, strict=True)),
            cases="5",
            bma_tab="0.5" if config[0] in "AB" else "2",
        )
        for config in product(*GRID.values())
    ]
    summary = dict(model, cases="720", bma_tab="1.0", worst="2.0", exceed="72")
    result = list(groups(summary, raw))
    assert result[0]["ratio"] == pytest.approx(1.0)
    assert result[0]["above_105"] == result[0]["lower"] == 72
    for dim in GRID:
        assert sum(r["cases"] for r in result if r["dimension"] == dim) == 720
    with pytest.raises(ValueError):
        list(groups(summary, raw[:-1] + raw[:1]))
    with pytest.raises(ValueError):
        list(groups(dict(summary, bma_tab="1.25"), raw))
    raw[3]["sha256"] = "a" * 64
    with pytest.raises(ValueError):
        list(groups(summary, raw))
