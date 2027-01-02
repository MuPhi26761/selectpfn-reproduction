import json

import pytest

from scripts.bilan import recovery_final
from scripts.standard_support import compare, decisions, evaluate, grid, summary


def example():
    return dict(
        p=8,
        design="C",
        active=[5, 6, 0, 7, 2, 1],
        q=[0.6, 0.9, 0.8, 0.1, 0.4, 0.7, 0.65, 0.5],
        indices=[0, 1, 2, 5, 6],
        selected=5,
        fnr=1 / 6,
        fpr=0.0,
        hit3=1,
        hit4=0,
        hit34=0.5,
        exact=0,
    )


def test_permuted_interaction_indices_and_strict_threshold():
    d = decisions(example())
    assert d["exact"] == 0 and d["inclusive"] == 1
    assert d["ties"] == 1 and d["pair"] == 1
    zero = decisions(dict(example(), design="A"))
    assert zero["pair"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(indices=[0, 1, 2, 5, 6, 7]),
        dict(exact=1),
        dict(selected=6),
        dict(fnr=float("nan")),
        dict(fpr=0.01),
        dict(hit34=1),
        dict(hit4=1),
        dict(q=[0.5] * 7 + [float("nan")]),
        dict(active=[5, 6, 0, 7, 0, 1]),
    ],
)
def test_reject_inconsistent_support_measurement(change):
    with pytest.raises(ValueError):
        decisions(dict(example(), **change))


def test_net_improvement_counts_discordant_groups_only():
    half = decisions(example())
    both = dict(half, exact=1, pair=2)
    sample = [(both, half), (both, half), (half, both), (half, half)]
    s = summary("C-800", sample, draws=20)
    assert (s["gained"], s["lost"], s["difference"]) == (2, 1, 0.25)
    assert s["exact_rate"] == 0.5 and s["both"] == 2 and s["one"] == 2 and s["neither"] == 0


def test_only_identical_simulations_can_be_paired():
    c = next(c for c in grid("support", reps=1) if c.design == "C")
    meta = [dict(step=k, sha256=v * 64) for k, v in [(80000, "a"), (4000, "b")]]
    inputs = []
    for h in meta:
        row = dict(example(), **c.metadata())
        row.update(q=row["q"] + [0.1] * (c.p - 8), fingerprint="a" * 24)
        row.update(method="main-0", step=h["step"], model=h["sha256"][:16])
        inputs.append({c.key: json.dumps(row)})
    assert compare(*inputs, [c], meta, draws=10)[0]["difference"] == 0
    inputs[1][c.key] = json.dumps(dict(row, fingerprint="b" * 24))
    with pytest.raises(ValueError, match="Different simulation"):
        compare(*inputs, [c], meta, draws=10)


def test_absent_grid_is_excluded(tmp_path):
    assert evaluate(tmp_path, tmp_path, tmp_path) == []


def test_guide_joins_all_67_estimates_and_rejects_a_mixed_grid():
    total = dict(
        group="all",
        cases=9720,
        exact=0,
        gained=0,
        lost=0,
        adapted_exact=0,
        tied_cases=0,
        inclusive_exact=0,
        difference=0.0,
        lo=0.0,
        hi=0.0,
    )
    cells = [total]
    reference = dict(statistic="estimate", available="540", expected="540", measured=0.0)
    points = [dict(reference, table="11", row="main-0", metric="exact_C800")]
    for design in ("A", "B", "C", "D", "L", "L10"):
        for n in (100, 300, 800):
            name = f"{design}-{n}"
            cells.append(dict(total, group=name, cases=540, fnr=1.0, fpr=0.0, both=0, one=0, neither=540))
            for key in ("exact", "fnr", "fpr"):
                row = dict(
                    reference, table="18", row=name, metric="main-0_" + key, measured=float(key == "fnr")
                )
                points.append(row)
                if key != "fpr" and n != 100 and design in ("C", "D", "L10"):
                    points.append(dict(row, table="4"))
    assert len(points) == 67
    assert "9,720" in recovery_final(cells, points)[1]
    with pytest.raises(ValueError, match="groups"):
        recovery_final(cells[:18], points)
    with pytest.raises(ValueError, match="totals"):
        recovery_final([dict(total, gained=1), *cells[1:]], points)
    for index in (0, 1, 23, 66):
        edited = list(points)
        edited[index] = dict(points[index], available="90")
        with pytest.raises(ValueError, match="disagrees"):
            recovery_final(cells, edited)
