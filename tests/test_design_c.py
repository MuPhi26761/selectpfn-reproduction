"""Independent finite calculations for the design-C covariance identities."""

from itertools import permutations

import numpy as np
import pytest
from scipy.integrate import quad

from scripts.design_c_marginals import COV_SQUARE, case_list, position_covariance, random_placement
from selectpfn.data import signal


@pytest.mark.parametrize("p,rho", [(6, 0.0), (7, 0.5), (20, 0.8)])
def test_random_placement(p, rho):
    direct = np.mean([rho ** abs(a - b) / 2 for a, b in permutations(range(p), 2)])
    assert abs(random_placement(p, rho) - direct) < 1.0e-14


def test_sign_pairing():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(120, 6))
    # Sign reversal cancels both product terms exactly.
    np.testing.assert_allclose(signal("C", a) - signal("C", -a), a[:, 5], atol=2.0e-15)
    np.testing.assert_allclose(position_covariance([0, 2, 7, 9, 10, 8], 0.8), [0.4, 0.4])


def test_second_order_covariance():
    def integrand(x):
        return (x * x - 1) * (1 - np.exp(-2 * x * x)) * np.exp(-x * x / 2) / np.sqrt(2 * np.pi)

    # Twice the positive half of the normal integral multiplied by 1/2.
    result, error = quad(integrand, 0, np.inf, epsabs=1.0e-12, epsrel=1.0e-12)
    assert error < 1.0e-12 and abs(result - COV_SQUARE) < 1.0e-12


def test_overlap_count():
    cases = case_list()
    assert len(cases) == len({c.key for c in cases}) == 5680
    assert sum(c.rho == 0 for c in cases) == 3720
