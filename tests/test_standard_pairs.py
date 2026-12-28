import math

import numpy as np
import pytest

from scripts import standard_pairs as sp
from scripts.bilan import standard_comparisons
from selectpfn.statistics import signed


def test_full_grid_controls_do_not_replace_the_smaller_tabpfn_panels(tmp_path):
    assert len(sp.methods("main")) == 12
    assert sp.methods("low") == ["linear", "dart", "lasso"]
    assert all(not m.startswith("tab_") for s in sp.plan() for m in sp.methods(s))
    assert not sp.eligible_final(tmp_path)


def test_stable_wilcoxon_with_zeros_ties_and_underflow():
    assert sp.log_probability(np.zeros(55)) == 0
    assert sp.log_probability(np.ones(7200)) < -1000
    x = np.tile([0.0, -0.5, 0.5, 1, -0.25, 0.25], 80)
    assert math.isclose(math.log10(signed(x)), sp.log_probability(x), abs_tol=1e-12)
    assert sp.log_probability(-x) == sp.log_probability(x)
    for bad in ([1] * 50, [np.nan] * 90, [x, x]):
        with pytest.raises(ValueError):
            sp.log_probability(bad)


def test_pairing_order_and_identity(monkeypatch):
    examples = list(sp.grid("low"))[:90]
    monkeypatch.setattr(sp, "grid", lambda _: examples)
    x = {
        c.key: dict(**c.metadata(), method="main-0", fingerprint=str(i), auprc=0.5, active=[0])
        for i, c in enumerate(examples)
    }
    y = {
        k: dict(r, method="linear", auprc=(i % 3) / 2) for i, (k, r) in enumerate(reversed(list(x.items())))
    }
    r = sp.analyze("low", "linear", x, y)
    assert r["wins"] == r["ties"] == r["losses"] == 30
    assert r["estimate"] == r["log10_p"] == 0.0
    k = next(iter(y))
    for edit in (dict(active=[1]), dict(fingerprint="other"), dict(auprc=1.1), dict(n=5)):
        with pytest.raises(ValueError):
            sp.analyze("low", "linear", x, {**y, k: dict(y[k], **edit)})
    del y[k]
    with pytest.raises(ValueError):
        sp.analyze("low", "linear", x, y)


def test_overview_rejects_repeated_scores_and_wrong_ledger():
    rows = []
    primary = []
    for m in sp.methods("low"):
        row = dict(
            study="low",
            table=20,
            reference=m,
            wins=2000,
            ties=150,
            losses=250,
            step=80000,
            cases=2400,
            standard_mean=0.91,
            reference_mean=0.86,
            estimate=0.05,
            lo=0.04,
            hi=0.06,
            wilcoxon_p=1e-25,
        )
        rows.append(row)
        for k in ("estimate", "lo", "hi", "cases", "wilcoxon_p"):
            primary.append(
                dict(
                    table=20,
                    row="main-0-vs-" + m,
                    metric={"cases": "count", "wilcoxon_p": "p"}.get(k, "delta"),
                    statistic=k if k in ("lo", "hi") else "estimate",
                    measured=row[k],
                    published=str(row[k]),
                    expected=2400,
                    available=2400,
                    reduced="False",
                    coverage="complete",
                )
            )
    assert "LinearPFN" in "\n".join(standard_comparisons(rows, primary, ["low"]))
    for group in (rows[1:], rows + [rows[0]], [dict(rows[0], wins=2001)] + rows[1:]):
        with pytest.raises(ValueError):
            standard_comparisons(group, primary, ["low"])
    primary[0]["measured"] += 0.0001
    with pytest.raises(ValueError):
        standard_comparisons(rows, primary, ["low"])
