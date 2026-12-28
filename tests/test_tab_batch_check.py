import numpy as np
import pytest

from scripts.tab_batch_check import DEFAULT_TEST, same_values, without_time


def test_all_queries_both_predictions_exactly():
    a = np.arange(DEFAULT_TEST, dtype=np.float32)
    b = a + 1
    out = same_values((a, b), (a.copy(), b.copy()))
    assert out["all"]["length"] == 256
    assert out["all"]["sha256"] != out["oracle"]["sha256"]
    assert without_time({"seconds": 0.1, "key": "x"}) == {"key": "x"}
    altered = b.copy()
    altered[-1] = np.nextafter(b[-1], np.float32(np.inf))
    for other in ((a, altered), (a,), (a.astype("d"), b), (a[:-1], b), (b, a)):
        with pytest.raises(ValueError):
            same_values((a, b), other)
    b[-1] = np.nan
    with pytest.raises(ValueError):
        same_values((a, b), (a, b))
