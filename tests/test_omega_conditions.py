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
