import pytest

from scripts.omega_diagnostic import CONDITIONS, interaction_cells


def make_rows():
    rows = []
    for n, snr in CONDITIONS:
        for i, value in enumerate((0.3, 0.5, 0.6)):
            # Columns 2 and 3 are decoys. The original interaction appears in positions 5 and 1.
            rows.append(
                dict(
                    n=n,
                    snr=snr,
                    rep=i,
                    active=[4, 0, 5, 1, 2, 3],
                    q=[0.0, value, 1.0, 1.0, 0.0, 0.6],
                    indices=[2, 3, 5] + ([1] if i == 2 else []),
                    hit34=1.0 if i == 2 else 0.5,
                )
            )
    return rows


def test_strict_cutoff_and_permuted_columns():
    results = list(interaction_cells(make_rows(), 3))
    assert len(results) == 2
    for r in results:
        assert (r["hits"], r["slots"], r["none"], r["one"], r["both"]) == (4, 6, 0, 2, 1)
        assert r["detection"] == pytest.approx(2 / 3)
        assert r["max_probability"] == 0.6


@pytest.mark.parametrize(
    "bad", [dict(rep=1), dict(indices=[1, 2, 3, 5]), dict(hit34=1.0), dict(active=[0, 1, 1, 1])]
)
def test_bad_interaction_cells(bad):
    records = make_rows()
    records[0].update(bad)
    with pytest.raises(ValueError):
        list(interaction_cells(records, 3))


def test_case_paired_delta_and_rejection_of_misaligned_schedules():
    from scripts.omega_diagnostic import schedule_deltas

    base = [
        dict(row, key=str(i), fingerprint="fp" + str(i), method="omega-00-0", step=2000, auprc=i / 10)
        for i, row in enumerate(make_rows())
    ]
    newer = [dict(r, step=40000, auprc=r["auprc"] + 0.125) for r in base]
    results = list(schedule_deltas(base, newer, "trial", draws=25))
    assert [(t["metric"], t["cases"]) for t in results] == [("auprc", 6), ("det_800", 3), ("det_1000", 3)]
    for key in ("estimate", "lo", "hi"):
        assert results[0][key] == pytest.approx(0.125)
        assert results[1][key] == results[2][key] == 0
    for extra in [
        dict(step=2000),
        dict(fingerprint="x"),
        dict(active=[]),
        dict(auprc=1.1),
        dict(method="omega-30-0"),
    ]:
        with pytest.raises(ValueError):
            list(schedule_deltas(base, [dict(newer[0], **extra), *newer[1:]], "trial", draws=25))
    with pytest.raises(ValueError):
        list(schedule_deltas(base, newer[1:], "trial", draws=25))
    with pytest.raises(ValueError):
        list(schedule_deltas(base + base[:1], newer + newer[:1], "trial", draws=25))


def test_conditional_differences_keep_the_two_decisions_together():
    import numpy as np

    from scripts.omega_diagnostic import paired_differences
    from selectpfn.data import grid

    cases = list(grid("sweep", 100))
    control = dict(auprc=np.ones(3000), hit34=np.full(3000, 0.5))
    trial = dict(
        auprc=np.zeros(3000),
        hit34=np.array([float(c.n == 800 and c.snr == 5) for c in cases]),
    )
    results = dict(paired_differences(trial, control, cases))
    assert set(dict(paired_differences(trial, control))) == set(trial)
    np.testing.assert_array_equal(results["auprc"], -np.ones(3000))
    np.testing.assert_array_equal(results["det_800"], np.full(100, 0.5))
    np.testing.assert_array_equal(results["det_1000"], np.full(100, -0.5))
    assert results["hit34"].size == 3000
    with pytest.raises(ValueError, match="100 paired"):
        list(paired_differences(trial, control, cases[:30]))
