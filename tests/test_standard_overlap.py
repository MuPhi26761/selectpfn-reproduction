import copy

import pytest

from scripts.standard_overlap import summarize

MODEL = "f" * 64


def fixture():
    common = dict(
        key="simulation/one",
        p=2,
        fingerprint="data-01",
        method="main-0",
        step=80000,
        model=MODEL[:16],
        q=[0.99, 0.02],
        active=[0],
        indices=[0],
        selected=1,
    )
    prediction = dict(
        common,
        test_fingerprint="held",
        draws=64,
        rmse=1.1,
        bma_rmse=1.1,
        mpm_rmse=1.2,
        crps=0.7,
        oracle_rmse=1.0,
    )
    return {
        "main": [common],
        "support": [copy.deepcopy(common)],
        "prediction": [prediction],
        "support_predict": [copy.deepcopy(prediction)],
        "calibration": [dict(key="0", p=1, q=[0.6], method="main-0", step=80000, model=MODEL[:16])],
    }


def evaluate(data):
    def series(name):
        return dict(study=name, method="main-0", sha256=MODEL, step=80000, full_schedule=True), data[name]

    return summarize(series, dict.fromkeys(data, 1))


def test_separate_count_of_calibration_inputs_and_predictions():
    result = evaluate(fixture())
    assert [r["new_inputs"] for r in result] == [1, 0, 0, 0, 0]
    assert [r["new_tests"] for r in result] == [0, 0, 1, 0, 0]
    assert sum(r["repeated_inputs"] for r in result) == 3
    assert sum(r["repeated_tests"] for r in result) == sum(r["calibration_ids"] for r in result) == 1


@pytest.mark.parametrize(
    "patch",
    [
        dict(key="new", fingerprint="different"),
        dict(key="new"),
        dict(fingerprint="different"),
        dict(test_fingerprint="other"),
        dict(draws=65),
        dict(rmse=1.05),
        dict(crps=0.71),
        dict(oracle_rmse=float("nan")),
        dict(q=[0.97, 0.02]),
        dict(q=[1, 2]),
        dict(active=[1]),
        dict(model="x"),
    ],
)
def test_repeated_cases_require_identical_predictions_and_identifiers(patch):
    data = fixture()
    data["support_predict"][0].update(patch)
    with pytest.raises(ValueError):
        evaluate(data)


def test_series_cannot_hide_missing_identifiers_or_duplicates():
    data = fixture()
    data["main"] *= 2
    with pytest.raises(ValueError):
        evaluate(data)
    data = fixture()
    data["support"].clear()
    with pytest.raises(ValueError):
        evaluate(data)
    data = fixture()
    data["calibration"][0]["key"] = "1"
    with pytest.raises(ValueError):
        evaluate(data)
    data = fixture()
    data["response"] = [dict(data["prediction"][0], key="other", fingerprint="different")]
    with pytest.raises(ValueError, match="held-out fingerprint"):
        evaluate(data)
