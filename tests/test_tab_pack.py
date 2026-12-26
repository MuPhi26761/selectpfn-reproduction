import numpy as np
import pytest

from selectpfn.tab import permutation_shap
from selectpfn.tab_pack import pack_shap, packed_shap, unpack_shap


class Oracle:
    def __init__(self):
        self.rows = 0
        self.calls = 0

    def predict(self, x):
        self.rows += len(x)
        self.calls += 1
        return np.sum(x * np.arange(1, x.shape[1] + 1), axis=1) + x[:, 0] * x[:, -1]


@pytest.mark.parametrize("p,b,m", [(1, 1, 1), (2, 5, 4), (20, 20, 30), (10, 9, 10)])
def test_exact_path_shap(monkeypatch, p, b, m):
    monkeypatch.setenv("TAB_CHUNK_CELLS", "60000")
    rng = np.random.default_rng(42)
    a = rng.standard_normal((b, p))
    x = rng.standard_normal((m, p))
    repeat = Oracle()
    optimized = Oracle()
    expected = permutation_shap(repeat, a, x, np.random.default_rng(851))
    actual = packed_shap(optimized, a, x, np.random.default_rng(851))
    np.testing.assert_array_equal(actual, expected)
    assert repeat.rows == m * b * (2 * p + 1)
    assert optimized.rows == b + m + m * b * (2 * p - 2)
    if p == 20:
        assert repeat.calls == 30 and optimized.calls == 8
    q, order = pack_shap(a, x, np.random.default_rng(851))
    reference = Oracle()
    values = unpack_shap(reference.predict(q), order, b)
    # Efficiency of the paired paths also holds for nonadditive interactions.
    np.testing.assert_allclose(
        values.sum(1), reference.predict(x) - reference.predict(a).mean(), atol=1e-12
    )


def test_incomplete_pack():
    with pytest.raises(ValueError):
        pack_shap(np.zeros((1, 1)), np.zeros((2, 2)), np.random.default_rng(0))
    with pytest.raises(ValueError):
        unpack_shap(np.array([1.0, 2.0]), np.array([[0, 1]]), 3)
    with pytest.raises(ValueError):
        pack_shap(np.zeros((0, 3)), np.zeros((2, 3)), np.random.default_rng(0))


def test_save_before_sustained_drain():
    from selectpfn.power import should_save

    assert should_save((19, 800, -10), None)
    assert should_save((8, 424, 2), -10)
    assert should_save((6, 320, 1), 2)
    assert not should_save((22, 1140, -10), -5)
    assert not should_save((8, 421, -1), 4)
    assert not should_save(None, None)
