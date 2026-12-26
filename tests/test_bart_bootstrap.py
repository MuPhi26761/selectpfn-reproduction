from itertools import product

import numpy as np
import pytest

from scripts.bart_bootstrap import order_pair, prints, sum_law


def test_false_counts_law_matches_full_ordered_enumeration():
    support = (0, 2, 3, 3)
    counts = np.asarray(list(map(sum, product(support, repeat=4))))
    expected = np.bincount(counts) / len(counts)
    np.testing.assert_allclose(sum_law([0.25, 0, 0.25, 0.5], 4), expected, atol=1e-14)
    with pytest.raises(ValueError):
        sum_law([0.3, 0.3], 2)


def test_print_rational_thousandths_on_ties():
    x = np.array([1395, 1405, 1407])
    rounded, tie = prints(x, 2000)
    assert tie.all()
    assert rounded.tolist() == [698, 702, 704]
    assert prints(x, 2000, True)[0].tolist() == [698, 703, 704]


def test_quantile_spacings():
    # Order ranks are one-based 50,51,1950,1951. Reconstruct them from a known
    # sample, then compare the four-rank shortcut to ordinary interpolation.
    u = np.random.default_rng(42).random((150, 2000))
    cdf = np.arange(1, 3001) / 3000
    values = np.searchsorted(cdf, u)
    exact = np.quantile(values, [0.025, 0.975], axis=1).T

    class Spacings:
        def dirichlet(self, alpha, size):
            assert sum(alpha) == 2001 and size == len(u)
            sample = np.sort(u, 1)
            ranks = np.cumsum(alpha[:-1]) - 1
            return np.diff(sample[:, ranks], axis=1, prepend=0.0, append=1.0)

    np.testing.assert_allclose(order_pair(cdf, Spacings(), len(u)) / 40, exact, rtol=0, atol=1e-10)
