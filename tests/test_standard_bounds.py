import math
from itertools import product

import pytest

from scripts.standard_bounds import display_status, envelopes, read, study_rows
from scripts.standard_pairs import methods
from selectpfn.statistics import holm


@pytest.mark.parametrize("unknown", [0, 1, 2, 3])
def test_bounds_cover_every_placement_including_ties(unknown):
    observed = dict(a=0.005, c=0.1, b=0.005, d=0.07, e=0.5)
    m = len(observed) + unknown
    bounds = envelopes({key: math.log10(value) for key, value in observed.items()}, m)
    results = []
    for unseen in product([0, 0.003, 0.005, 0.045, 0.07, 0.1, 0.2, 0.5, 1], repeat=unknown):
        results.append(holm(dict(observed, **{f"u{i}": value for i, value in enumerate(unseen)})))
    for key in observed:
        adjusted = [r[key] for r in results]
        assert tuple(10**v for v in bounds[key]) == pytest.approx((min(adjusted), max(adjusted)))


def test_no_underflow_or_display_claim_at_a_rounding_boundary():
    lo, hi = envelopes({"first": -1000.0, "last": -310}, 27)["first"]
    assert hi == pytest.approx(-1000 + math.log10(27))
    assert display_status((lo, hi), "<1e-300") == "forced_match"
    assert display_status((-320, -300), "<1e-300") == "undetermined"
    assert display_status((-305, -289), "<1e-300") == "undetermined"
    assert display_status((-299.9, -289), "<1e-300") == "forced_difference"
    assert display_status((-9, -9), "1.0e-9") == "forced_match"
    assert display_status((-10, -9.5), "1.0e-9") == "forced_difference"
    assert display_status((-12, -9), "1.0e-9") == "undetermined"
    for invalid in [0.1, math.nan, -math.inf]:
        with pytest.raises(ValueError):
            envelopes({"a": invalid}, 2)
    with pytest.raises(ValueError):
        envelopes({"a": -1, "b": -2}, 1)


def test_unmeasured_tests_keep_their_own_status():
    from pathlib import Path

    measured = [
        dict(
            study="low",
            table=20,
            reference=name,
            step=80000,
            cases=2400,
            wins=2000,
            ties=400,
            losses=0,
            log10_p=-400,
            wilcoxon_p=0,
        )
        for name in methods("low")
    ]
    targets = read(Path("reference/targets.csv"))
    result = list(study_rows("low", measured, targets))
    assert len(result) == 4 and {r["family"] for r in result} == {8}
    (missing,) = [r for r in result if r["display"] == "raw_missing"]
    assert missing["row"] == "main-0-vs-tab_shap"
    assert missing["log10_holm_upper"] == ""
    measured[0]["step"] = 4000
    with pytest.raises(ValueError):
        list(study_rows("low", measured, targets))
