import numpy as np
import pytest

from scripts.standard_sweep import cells, decisions, threshold
from selectpfn.data import grid
from selectpfn.numerics import C_VAR, SIN_K2


def example(a, b):
    q = np.zeros(50)
    active = [42, 0, 5, 24, 8, 1]
    q[active] = [1.0, 1.0, a, b, 0.1, 0.2]
    return dict(
        q=q,
        active=active,
        indices=list(np.flatnonzero(q > 0.5)),
        hit12=1.0,
        hit34=((a > 0.5) + (b > 0.5)) / 2,
    )


def test_sweep_recovers_the_pair_after_permuting_columns():
    row = example(0.5, 0.501)
    assert decisions(row) == (2, 1)
    with pytest.raises(ValueError):
        decisions(dict(row, hit34=1))
    with pytest.raises(ValueError):
        decisions(dict(row, active=[1, 1, 2, 3, 4, 5]))
    with pytest.raises(ValueError):
        decisions(dict(row, indices=[0]))


def test_sweep_reconstructs_both_rates_and_information_threshold():
    data = []
    for c in grid("sweep"):
        x = c.n * c.snr * SIN_K2 / C_VAR
        # A slope of one with a prespecified 50% crossing at 200.
        score = 0.99 if c.rep < round(100 * x / (x + 200)) else 0.02
        data.append(dict(**c.metadata(), **example(score, score)))
    output = list(cells(data))
    assert len(output) == 60
    assert all(r["one"] == 0 and r["detected"] == 2 * r["both"] for r in output)
    assert threshold(output, "12") == ("<56", None, None)
    t, lo, hi = threshold(output, "34")
    assert lo < t < hi and abs(t - 200) < 2
    with pytest.raises(ValueError):
        threshold(output[:-1], "34")
    with pytest.raises(ValueError):
        threshold(output[:-1] + [dict(output[-1], one=1)], "34")
    with pytest.raises(ValueError):
        list(cells(data[1:]))
