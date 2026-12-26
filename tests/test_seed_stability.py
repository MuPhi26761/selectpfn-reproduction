import pytest

from scripts.seed_stability import align, results, within_cell


def fixture():
    return [
        [
            dict(
                design="AC"[g],
                n=100,
                p=50,
                rho=0.0,
                snr=1,
                rep=rep,
                key=f"{g}-{rep}",
                data_seed=f"seed{g}{rep}",
                fingerprint=f"dataset{g}{rep}",
                active=[2],
                indices=[2] if g else [],
                auprc=(model + 1) / 10 + g / 2,
                exact=g,
            )
            for g in range(2)
            for rep in (0, 1)
        ]
        for model in range(3)
    ]


def test_stratified_seed_average():
    runs = fixture()
    runs[2].reverse()
    res = within_cell(align(runs), "auprc", "auprc", 2000)
    assert res["datasets"] == 4 and res["evaluations"] == 12
    assert res["settings"] == 2 and res["repetitions"] == 2
    assert res["estimate"] == pytest.approx(0.45)
    assert res["seed_sd"] == pytest.approx(0.1)
    # No variation between repetitions inside either setting.
    assert res["case_lo"] == pytest.approx(0.45)
    assert res["case_hi"] == pytest.approx(0.45)
    for i, run in enumerate(runs):
        for row in run:
            row["auprc"] = int(row["rep"] == i)
    # At each repetition just one of the three fitted models scores one.
    both = within_cell(align(runs), "auprc", "auprc", 2000)
    assert both["case_lo"] == both["case_hi"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="same number"):
        within_cell(align(runs)[:-1], "auprc", "auprc", 100)


def test_seed_identity():
    for name, value in [("active", [3]), ("data_seed", "other"), ("fingerprint", "mismatch")]:
        runs = fixture()
        runs[1][0][name] = value
        with pytest.raises(ValueError, match="Dataset"):
            align(runs)
    runs = fixture()
    runs[2][0] = runs[2][1]
    with pytest.raises(ValueError, match="duplicated"):
        align(runs)


def test_bound_for_zero_recoveries_counts_datasets_only():
    runs = fixture()
    for run in runs:
        for item in run:
            item["exact"] = 0
    result = within_cell(align(runs), "exact", "exact_C800", 1000)
    assert result["case_lo"] == result["case_hi"] == 0
    assert result["upper_95_any_fit"] == pytest.approx(1 - 0.05 ** (1 / 4))


def test_partial_jobs_and_empty_selections():
    runs = fixture()

    class Data:
        def get(self, study, method):
            return runs[int(method[-1])]

    jobs = [dict(study="main", method=f"main-{k}", complete=True, role="model") for k in range(3)]
    assert results(Data(), jobs[:-1], 100) == ([], {})
    metrics, counts = results(Data(), jobs, 100)
    assert len(metrics) == 3
    assert metrics[2]["settings"] == 1 and metrics[2]["datasets"] == 2
    assert counts == dict(datasets=4, agree=4, all_empty=2, any_exact=2, all_exact=2)
