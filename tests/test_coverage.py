"""Exercise every report path on explicit in-memory fixtures. No files are fitted or scored."""

import csv
from pathlib import Path

import numpy as np

from selectpfn.aggregate import Ledger, expected
from selectpfn.bench import STUDIES
from selectpfn.budget import control_panel, record_count
from selectpfn.data import grid
from selectpfn.evaluate import recommended
from selectpfn.prior import DEPENDENCE, FAMILIES
from selectpfn.report import printed
from selectpfn.supplement import additional, figures
from selectpfn.train import REGISTRY


def test_full_ledger_routes(tmp_path):
    """Ensure every field is reachable. Values are arbitrary, never written to disk."""
    ledger = Ledger(tmp_path, draws=3, bins=10)

    def register(st, m, rows):
        count = expected(st, m)
        assert len(rows) == count
        ledger.data[st, m] = rows
        ledger.status[st, m] = dict(records=count, expected=count, reduced=False)

    # Reuse the same fixtures across methods for speed. Method equality deliberately
    # exercises the all-ties branch of the signed-rank test.
    panels = {}
    for st in ("main", "prediction", "low", "support", "support_predict", "known", "response", "sweep"):
        rows = []
        for i, c in enumerate(grid({"support_predict": "support"}.get(st, st))):
            frac = ((c.rep + 1) % 11) / 10
            hit = float((c.n * c.snr) / (c.n * c.snr + 750) > (c.rep + 0.5) / 100)
            d = dict(
                key=c.key,
                fingerprint="TEST-ONLY-" + c.key,
                design=c.design,
                n=c.n,
                p=c.p,
                rho=c.rho,
                snr=c.snr,
                source=c.source,
                rep=c.rep,
                auprc=frac,
                auroc=0.5,
                tpr=frac,
                fdp=0.5,
                exact=float(i % 3 == 0),
                fnr=0.5,
                fpr=0.05,
                hit34=hit,
                hit12=hit,
                hit3=hit,
                hit4=hit,
                hit5=hit,
                selected=2,
                nulls=1,
                null_share=0.5,
                crps=0.1,
                rmse=1.0,
                ratio_noise=1.0,
                oracle_rmse=0.9,
                bma_rmse=1.0,
                mpm_rmse=1.1,
                oracle_noise=1.0,
                seconds=0.1,
                prediction_seconds=0.2,
            )
            rows.append(d)
        panels[st] = rows
        for m in set(STUDIES.get(st, "").split()) | {name for name in REGISTRY if st in recommended(name)}:
            register(st, m, rows[: expected(st, m)])
    rows = []
    for i in range(10000):
        p = (20, 50, 101)[i % 3]
        f = (*FAMILIES, "null")[i % 8]
        s = 0 if f == "null" else (2, 7, 12)[i % 3]
        rows.append(
            dict(
                key=str(i),
                n=(70, 170, 380)[i % 3],
                p=p,
                active=list(range(s)),
                family=f,
                snr=(0.5, 2.0, 10.0)[i % 3],
                dep=DEPENDENCE[i % 4],
                q=np.linspace(0.001, 0.999, p),
            )
        )
    for m in ("main-0", "main-1", "main-2", "large"):
        register("calibration", m, rows)
    register("numerics", "meta", rows)
    from selectpfn.numerics import moment_block

    register("numerics", "moments", [moment_block(i, 20) for i in range(64)])
    register(
        "numerics",
        "openml",
        [
            dict(source=m, p=20, n=30, openml=0, median_max_abs=0.7)
            for m in ("superconduct", "us_crime", "tecator", "topo_2_1")
        ],
    )
    controls = [
        dict(
            key=str(i),
            group="big" if i % 3 == 0 else "small",
            type="exact" if i % 2 else "second",
            fdr_10=0.1,
            power_10=0.4,
            fdr_20=0.2,
            power_20=0.7,
        )
        for i in range(9600)
    ]
    for m in ("rf", "lasso", "knockoff"):
        register("knockoff", m, controls)
    register("sign", "knockoff", [dict(flip_max=0.0, naive_max=0.001, bit_equal=True)] * 20)
    base = [
        dict(key=str(i), pip=[0.48 if i % 2 else 0.28, 0.8], active=[1], log_pred=[-1.0])
        for i in range(2000)
    ]
    model = [dict(key=str(i), pip=[0.55, 0.7], mask=[True, True], log_pred=[-1.1]) for i in range(2000)]
    register("numerics", "gp", base)
    for m in ("gp-25k", "gp-100k", "gp-large"):
        register("gp", m, model)
    for m in ("dart", "gpard"):
        register("numerics", m, model)
    register("numerics", "audit", [dict(violations=0, frozen=0, family="linear")] * 114000)
    register(
        "numerics",
        "toy",
        [dict(t=1 + i % 7, pip=[float(i % 7 > i % 5)] * 7, log_spurious_ratio=-1.0) for i in range(2100)],
    )
    ledger.calculate()
    ref = Path("reference")
    with (ref / "targets.csv").open(newline="") as fp:
        keys = {(int(r["table"]), r["row"], r["metric"], r["statistic"]) for r in csv.DictReader(fp)}
    assert len(keys) == 1465
    assert keys <= ledger.entries.keys(), sorted(keys - ledger.entries.keys())
    assert all(ledger.entries[k]["coverage"] == "complete" for k in keys)
    text = additional(ledger, ref, printed)
    assert all(r["measured"] is not None for r in text), [
        r["quantity"] for r in text if r["measured"] is None
    ]
    series = figures(ledger, ref)
    assert len(series) == 190
    assert all(r["coverage"] == "complete" for r in series), [
        r for r in series if r["coverage"] != "complete"
    ]

    # Use the same in-memory fixture to test routing under the smaller denominators.
    # These values exercise report logic only and are never serialized as results.
    adapted = Ledger(tmp_path, draws=3, bins=10, family_panel="balanced")
    for (study, method), rows in ledger.data.items():
        task, panel = control_panel(study, method, "balanced")
        n = record_count(task, panel) if task else len(rows)
        subset = rows[:n]
        if study == "sweep":
            # Spread the test-only detection quantiles over 20 replicates to exercise
            # both confidence bounds. Holding the 100-replicate law would put all
            # of the smallest quantiles below the first observed information index.
            subset = []
            for r in rows[:n]:
                x = r["n"] * r["snr"]
                hit = float(x / (x + 750) > (r["rep"] + 0.5) / 20)
                subset.append(dict(r, hit12=hit, hit34=hit))
        adapted.data[study, method] = subset
        adapted.status[study, method] = dict(records=n, expected=expected(study, method), reduced=True)
    adapted.calculate()
    assert keys <= adapted.entries.keys(), sorted(keys - adapted.entries.keys())
    assert all(adapted.entries[k]["coverage"] != "complete" for k in keys)
    assert all(r["measured"] is not None for r in additional(adapted, ref, printed))
    assert len(figures(adapted, ref)) == 190
