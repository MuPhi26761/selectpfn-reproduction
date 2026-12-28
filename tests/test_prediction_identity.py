from types import SimpleNamespace

import numpy as np
import pytest

from scripts import prediction_identity as check
from selectpfn.data import DEFAULT_TEST, grid, seed


def sample():
    case = next(iter(grid("prediction", 1)))
    data = SimpleNamespace(
        test=np.empty((DEFAULT_TEST, case.p)),
        active=np.array([0]),
        fingerprint=lambda: "train",
        test_fingerprint=lambda: "test",
        sigma=2.0,
    )
    common = dict(
        **case.metadata(),
        fingerprint="train",
        test_fingerprint="test",
        rmse=4.0,
        ratio_noise=2.0,
    )
    prediction = dict(
        **common,
        method="main-0",
        model="a" * 16,
        step=4000,
        draws=64,
        bma_rmse=4.0,
        oracle_rmse=3.0,
        oracle_noise=1.5,
        active=[0],
        exact=True,
        q=[0.6, 0.5] + [0.0] * (case.p - 2),
        indices=[0],
        auprc=1.0,
        auroc=1.0,
    )
    ref = dict(
        **common,
        oracle_rmse=2.5,
        method="tab_all",
        precision="fp32",
        backend="mlx",
        ensemble=8,
        method_seed=str(seed(case.key, "tab_all") % (2**31 - 1)),
    )
    return case, data, prediction.copy(), prediction, ref


def test_regenerated_grid_handles_optional_reference():
    case, d, train, pred, ref = sample()
    expected = f"{case.key} train test\n".encode()
    assert check.check_case(case, d, train, pred) == check.check_case(case, d, train, pred, ref) == expected
    train["q"] = pred["q"] = [0.6, 0.51] + [0.0] * (case.p - 2)
    with pytest.raises(ValueError, match="selection rule"):
        check.check_case(case, d, train, pred, ref)


@pytest.mark.parametrize(
    "row,field,value",
    [
        (2, "model", "x"),
        (2, "q", []),
        (3, "active", [1, 2]),
        (3, "oracle_noise", 3.0),
        (3, "ratio_noise", 2.4),
        (3, "draws", 63),
        (3, "test_fingerprint", "changed"),
        (4, "method_seed", "bad"),
        (4, "ensemble", 1),
        (4, "precision", "bf16"),
        (4, "fingerprint", "bad"),
        (4, "test_fingerprint", "changed"),
        (4, "oracle_rmse", float("nan")),
    ],
)
def test_mixed_models_or_splits_are_rejected(row, field, value):
    args = sample()
    args[row][field] = value
    with pytest.raises(ValueError):
        check.check_case(*args)


def test_wrong_archive_never_opens(tmp_path):
    path = tmp_path / "records.zip"
    path.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="digest mismatch"):
        check.audit(path, dict(archive_sha256="0" * 64))
