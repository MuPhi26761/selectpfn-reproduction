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


def test_table9_schedules_compare_only_common_repeats_and_check_grid_identity():
    from scripts.bilan import table9_designs

    totals, cells = [], []
    for step, reps in [(4000, 1), (4000, 5), (80000, 1), (80000, 5), (80000, 10)]:
        reduced = step == 4000
        tag = dict(
            model="main-0", step=str(step), sha256=("d" if reduced else "a") * 64, replicates=str(reps)
        )
        totals.append(
            dict(
                tag,
                cases=str(144 * reps),
                bma_tab="2" if reduced else "1",
                worst="2",
                exceed="144" if reduced else "72",
            )
        )
        for config in product(*GRID.values()):
            cells.append(
                dict(
                    tag,
                    **dict(zip(GRID, config, strict=True)),
                    cases=str(reps),
                    bma_tab="2" if reduced or config[0] in "CD" else "0.5",
                )
            )
    assert not table9_designs(totals[:2], cells[:288])
    report = "\n".join(table9_designs(totals, cells[::-1]))
    assert "| Ensemble | 720 | 2,0000 | 0 / 144 | 1,0000 | 72 / 144 |" in report
    assert "| A | 180 | 2,0000 | 0 / 36 | 0,5000 | 36 / 36 |" in report
    with pytest.raises(ValueError):
        table9_designs(totals, cells[:-1])
    with pytest.raises(ValueError):
        table9_designs(totals, cells[:-1] + [cells[0]])
    with pytest.raises(ValueError):
        table9_designs(totals, cells[:-1] + [dict(cells[-1], model="large")])
    with pytest.raises(ValueError):
        table9_designs(totals, cells[:-1] + [dict(cells[-1], sha256="d" * 64)])
