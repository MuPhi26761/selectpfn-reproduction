"""Recomputed prose and appendix results, and measurement-to-plot alignment."""

from __future__ import annotations

import csv
import json
from collections import defaultdict

from .aggregate import CONTROLS, MODELS, col, filtered, mean, paired
from .numerics import C_VAR, SIN_K2

LINKS = {
    "EoneMAE": (7, "gp-100k", "mae"),
    "EoneMPM": (7, "gp-100k", "agreement"),
    "EoneLMAE": (7, "gp-large", "mae"),
    "EoneLMPM": (7, "gp-large", "agreement"),
    "EoneLNT": (7, "gp-large", "unambiguous"),
    "EoneLNLL": (7, "gp-large", "nll_gap"),
    "EthreeFDRTwol": (1, "large", "fdp"),
    "EthreeFDRDart": (1, "dart", "fdp"),
    "EthreeSizeGain": (15, "large-vs-main-0", "delta"),
    "EthreeSizeGainlo": (15, "large-vs-main-0", "delta", "lo"),
    "EthreeSizeGainhi": (15, "large-vs-main-0", "delta", "hi"),
    "EfourGMTwos": (9, "main-0", "bma_tab"),
    "EfourGMTwol": (9, "large", "bma_tab"),
    "ExactCeightOne": (5, "ablation", "exact"),
    "ExactCeightTwos": (5, "main-0", "exact"),
    "ExactCeightTwol": (18, "C-800", "large_exact"),
    "EfiveFDRbig": (10, "big-exact-knockoff", "fdr_10"),
    "EfivePowbig": (10, "big-exact-knockoff", "power_10"),
    "EfiveFDRbigTwo": (10, "big-exact-knockoff", "fdr_20"),
    "EfivePowbigTwo": (10, "big-exact-knockoff", "power_20"),
    "EfivePowLassobig": (10, "big-exact-lasso", "power_10"),
    "EfivePowsmallTwo": (10, "small-exact-knockoff", "power_20"),
    "EfivePowLassosmallTwo": (10, "small-exact-lasso", "power_20"),
    "SeedSD": (11, "mean", "auprc", "sd"),
    "LowAUPRCLinearPFN": (3, "linear", "auprc"),
    "LowAUPRCCLinearPFN": (3, "linear", "C"),
    "LowAUPRCTwos": (3, "main-0", "auprc"),
    "LowAUPRCCTwos": (3, "main-0", "C"),
    "LowAUPRCTwol": (3, "large", "auprc"),
    "LowAUPRCCTwol": (3, "large", "C"),
    "EsevenAUPRCTwol": (12, "large", "auprc"),
    "EsevenFDRTwol": (12, "large", "fdp"),
    "EsevenbNullTwol": (13, "large", "null_share"),
    "EsevenbSelTwol": (13, "large", "selected"),
    "EsevenbNullLasso": (13, "lasso", "null_share"),
    "EsevenbNullLassoNet": (13, "lassonet", "null_share"),
    "EsevenbSelLassoNet": (13, "lassonet", "selected"),
    "EsevenbNullBART": (13, "bart", "null_share"),
}


def source_value(ledger, t, r, k, stat="estimate"):
    return ledger.entries.get((t, r, k, stat), {})


def full(ledger, *sources):
    status = [ledger.status.get(src, {}) for src in sources]
    if not status or not all(r.get("records", 0) > 0 for r in status):
        return "missing"
    if not all(r["records"] == r["expected"] for r in status):
        return "partial"
    if any(r["reduced"] for r in status):
        return "reduced"
    return "complete"


def additional(ledger, ref, printed):
    macros = json.loads((ref / "inline.json").read_text())
    usage = json.loads((ref / "inline_usage.json").read_text())
    cases = {k: v for k, v in macros.items() if usage[k]}
    cases["EsevenMaxP"] = cases["EsevenMaxP"].replace("$", "").replace(r"\times10^{", "e").replace("}", "")
    found = {}
    for k, target in LINKS.items():
        a = source_value(ledger, *target)
        found[k] = (a.get("measured"), a.get("coverage", "missing"), f"Table {target[0]}")
    for ext, field in [("", "estimate"), ("lo", "lo"), ("hi", "hi")]:
        found["EthreePriorGain" + ext] = (
            ledger.details.get("prior_gain", {}).get(field),
            full(ledger, ("main", "main-0"), ("main", "ablation")),
            "Section 5 · paired gain",
        )
    gp = ledger.details.get("gp", {}).get("gp-large", {})
    for k, key in [
        ("EoneNearTieShare", "near_share"),
        ("EoneLRegret", "regret"),
        ("EoneLRegretBound", "refined"),
    ]:
        v = gp.get(key)
        if key == "near_share" and v is not None:
            v *= 100
        found[k] = (v, full(ledger, ("numerics", "gp"), ("gp", "gp-large")), "Section 5 · posterior")
    for t, prefix, competitors in [
        (15, "Ethree", CONTROLS),
        (12, "Eseven", "lassonet bart dart lasso scad group hsic".split()),
    ]:
        if t == 15:
            gaps = [source_value(ledger, 15, "large-vs-" + m, "delta").get("measured") for m in competitors]
            status = full(ledger, *(("main", m) for m in ["large", *competitors]))
        else:
            gaps = [
                ledger.details["known_deltas"].get("large-vs-" + m, {}).get("delta") for m in competitors
            ]
            status = full(ledger, *(("known", m) for m in ["large", *competitors]))
            p = [ledger.details["known_deltas"].get("large-vs-" + m, {}).get("holm") for m in competitors]
            found["EsevenMaxP"] = (
                max(p) if None not in p else None,
                status,
                "Section 6 · seven Holm tests",
            )
            a = {m: source_value(ledger, 12, m, "auprc").get("measured") for m in competitors}
            status_best = full(ledger, *(("known", m) for m in competitors))
            winner = max(a, key=a.get) if None not in a.values() else None
            names = {
                "lassonet": "LassoNet",
                "scad": "SCAD",
                "bart": "BART",
                "dart": "DART",
                "group": "Group-MCP NN",
                "lasso": "Lasso",
                "hsic": "HSIC-Lasso",
            }
            found["EsevenBest"] = (names.get(winner), status_best, "Section 6 · strongest competitor")
            found["EsevenBestAUPRC"] = (a.get(winner), status_best, "Section 6 · strongest competitor")
        for op, stat in [(min, "Min"), (max, "Max")]:
            found[prefix + stat + "Gap"] = (
                op(gaps) if None not in gaps else None,
                status,
                "Paired margins",
            )
    grouped = defaultdict(list)
    for a, b in paired(ledger.get("main", "main-0"), ledger.get("main", "dart")):
        if a["rho"] > 0:
            grouped[tuple(a[k] for k in ("design", "n", "p", "rho", "snr"))].append(a["auprc"] - b["auprc"])
    wins = 100 * mean([float(mean(x) > 0) for x in grouped.values()]) if grouped else None
    found["EthreeCorrFrac"] = (
        wins,
        full(ledger, ("main", "main-0"), ("main", "dart")),
        "Correlated settings only",
    )
    fpr = [
        e["measured"]
        for (t, r, k, s), e in ledger.entries.items()
        if t == 18 and k == "large_fpr" and s == "estimate"
    ]
    found["FPRmaxTwol"] = (max(fpr, default=None), full(ledger, ("support", "large")), "Table 18 maximum")
    times = ledger.details["times"]
    for k, m in (
        ("RuntimeSPTwos", "main-0"),
        ("RuntimeSPTwol", "large"),
        ("RuntimeDart", "dart"),
        ("RuntimeBMA", "bma"),
    ):
        t = times.get(m, {}).get("mean")
        found[k] = (t, "hardware", "Mean seconds per p=500 dataset, different hardware")
    for k, m in (("RuntimeSpeedTwos", "main-0"), ("RuntimeSpeedTwol", "large")):
        ratio = times["dart"]["mean"] / times[m]["mean"] if "dart" in times and m in times else None
        found[k] = (ratio, "hardware", "Different hardware")
    assert set(cases) == set(found), (set(cases) - set(found), set(found) - set(cases))
    rows = []

    def add(source, claim, reported, measured, state):
        if measured is None:
            state = "missing"
        s, match, delta = printed(reported, measured)
        rows.append(
            dict(
                source=source,
                quantity=claim,
                published=reported,
                measured=measured,
                display=s,
                difference=delta,
                status=state if state != "complete" else "match" if match else "different",
            )
        )

    for name, p in cases.items():
        v, state, desc = found[name]
        add(desc, name, p, v, state)
    toy = ledger.details.get("toy", {})
    status = full(ledger, ("numerics", "toy"))
    for j, p in enumerate(("29.2", "35.1", "40.1", "44.2", "48.8", "51.2", "54.9")):
        add("Appendix B.5", f"t50[{j}]", p, toy.get("threshold", [None] * 7)[j], status)
    for key, p in [("heuristic_rmse", "0.82"), ("straight_rmse", "0.99"), ("spurious_below_half", "0.78")]:
        add("Appendix B.5", key, p, toy.get(key), status)
    for idx, p in [(0, "7.4"), (6, "4.0")]:
        add("Appendix B.5", f"t50 over L [{idx}]", p, toy.get("ratio", [None] * 7)[idx], status)
    for m, p in (("main-0", "0.36"), ("large", "0.52"), ("ablation", "0.06")):
        r = ledger.details["interaction"].get(m + "/800", {})
        state = full(ledger, ("support", m))
        add("Section 5.4", f"{m} detection x3,x4 at n=800", p, r.get("estimate"), state)
        if m == "ablation":
            add("Appendix B.5", "x5 detection at SNR=1, n=800", "0.98", r.get("hit5_snr1"), state)
            add("Appendix B.5", "x3,x4 detection at SNR=1, n=800", "0.00", r.get("hit34_snr1"), state)
    for n, pubs in [
        (800, ("0.01", "0.06", "0.12", "0.57", "0.82")),
        (1000, ("0.09", "0.30", "0.40", "0.99", "1.00")),
    ]:
        for w, p in zip([0, 1, 3, 12, 30], pubs):
            names = [f"omega-{w:02d}-{s}" for s in range(2 if w else 1)]
            values = [source_value(ledger, 6, m, "det_" + str(n)).get("measured") for m in names]
            add(
                "Section 5.4",
                f"Seed-average detection, n={n}, omega={w / 100}",
                p,
                mean(values) if None not in values else None,
                full(ledger, *(("sweep", m) for m in names)),
            )
    for k, p in [("naive", "7.0e-3"), ("exact", "0")]:
        v = ledger.details.get("flip", {}).get(k)
        add("Appendix B.4", "Swap error " + k, p, v, full(ledger, ("sign", "knockoff")))
        if k == "exact" and v is not None and v != 0.0:
            rows[-1]["display"] = f"{v:.6g}"
            if rows[-1]["status"] == "match":
                rows[-1]["status"] = "different"
    audit = ledger.details.get("audit", {})
    for k, p in [("affected", "1"), ("rate", "5e-6"), ("upper_95", "1.5e-4")]:
        add("Appendix B.5", "Label audit " + k, p, audit.get(k), full(ledger, ("numerics", "audit")))
    for name, key, p in (("gp-25k", "nll_gap", "0.036"), ("gp-100k", "nll_gap", "0.024")):
        v = source_value(ledger, 7, name, key)
        add("Section 5.4", "Predictive gap " + name, p, v.get("measured"), v.get("coverage"))
    truth = ledger.details.get("gp_truth", {})
    state = full(ledger, ("numerics", "gp"))
    add("Appendix B.3", "Pooled variable count", "17961", truth.get("variables"), state)
    frac = truth.get("fraction_ambiguous")
    add("Appendix B.3", "Near-ties (%)", "4.9", 100 * frac if frac is not None else None, state)
    for key, pair in [
        ("regret", ("0.0222", "0.0154")),
        ("refined", ("0.041", "0.031")),
        ("twice_error", ("0.094", "0.074")),
        ("sqrt_twice_kl", ("0.290", "0.242")),
        ("near_share", ("36", "44")),
        ("margin_on_disagreement", ("0.22", "0.18")),
        ("misclassification_bound_holds", ("1", "1")),
    ]:
        for name, p in zip(("gp-25k", "gp-100k"), pair):
            v = ledger.details.get("gp", {}).get(name, {}).get(key)
            label = key
            if key == "near_share":
                label += " (%)"
                if v is not None:
                    v *= 100
            if isinstance(v, bool):
                v = int(v)
            add("Appendix B.3", f"{name} {label}", p, v, full(ledger, ("numerics", "gp"), ("gp", name)))
    status = full(ledger, ("numerics", "gp"), ("gp", "gp-large"))
    v = gp.get("disagree")
    add(
        "Section 5.4",
        "Individual variable agreement",
        "95.8",
        100 * (1 - v) if v is not None else None,
        status,
    )
    v = ledger.details.get("gp_truth", {}).get("fraction_ambiguous")
    add(
        "Section 5.4",
        "Near-ties (%)",
        "5",
        100 * v if v is not None else None,
        full(ledger, ("numerics", "gp")),
    )
    for key, p in [("mpm_oracle", "8.7"), ("bma_oracle", "7.3")]:
        v = source_value(ledger, 9, "main-0", key).get(
            "measured", ledger.details["prediction"].get("main-0", {}).get(key)
        )
        add(
            "Section 5.4",
            key + " excess RMSE (%)",
            p,
            100 * (v - 1) if v is not None else None,
            full(ledger, ("prediction", "main-0")),
        )
    for r, p in [("main-0-vs-linear", "0.046"), ("large-vs-linear", "0.054")]:
        v = source_value(ledger, 20, r, "delta", "lo")
        add("Section 5.4", r + " lower CI in prose", p, v.get("measured"), v.get("coverage"))
    for metric, label, target in (
        ("sin_gap", "Design C sine gap", "0.275"),
        ("threshold_gap", "Design C threshold gap", "0.249"),
        ("toy_gap", "Toy sine gap", "0.272"),
    ):
        moments = ledger.details.get("moments", {}).get("estimates", {}).get(metric, {})
        add("Appendix B.5", label, target, moments.get("estimate"), full(ledger, ("numerics", "moments")))
    for name, p in (("superconduct", "77"), ("us_crime", "98"), ("tecator", "25"), ("topo_2_1", "189")):
        meta = ledger.details.get("openml", {}).get(name, {})
        status = full(ledger, ("numerics", "openml"))
        add("Section 6.1", name + " retained predictors", p, meta.get("p"), status)
        if name in ("tecator", "topo_2_1"):
            add(
                "Section 6.1",
                name + " median maximum absolute correlation",
                "0.70" if name == "tecator" else "0.95",
                meta.get("median_max_abs"),
                status,
            )
    for t, m, k, target in (
        (1, "large", "auprc", "0.771"),
        (1, "main-0", "auprc", "0.754"),
        (1, "lassonet", "auprc", "0.543"),
        (1, "large", "exact", "0.215"),
        (15, "large-vs-tab_perm", "delta", "0.16"),
        (3, "linear", "fdp", "0.113"),
        (3, "tab_shap", "auprc", "0.825"),
        (7, "gp-25k", "mae", "0.047"),
        (8, "main-0", "ece", "0.0005"),
        (8, "large", "ece", "0.0009"),
        (10, "big-second-knockoff", "fdr_10", "0.08"),
    ):
        v = source_value(ledger, t, m, k)
        add("Section 5.4", m + " " + k + " in prose", target, v.get("measured"), v.get("coverage"))

    def endpoints(section, desc, pair, values, state):
        complete = values and all(v is not None for v in values)
        for label, op, pub in zip(("minimum", "maximum"), (min, max), pair):
            add(section, desc + " " + label, pub, op(values) if complete else None, state)

    for study, t, methods, metric, pair, scope in (
        (
            "main",
            1,
            "lasso enet mcp scad group lassonet bart",
            "fdp",
            ("0.38", "0.92"),
            "Main competing selectors",
        ),
        ("low", 3, "main-0 large", "fdp", ("0.068", "0.070"), "Low dimensional SelectPFN"),
        (
            "known",
            12,
            "lassonet bart dart lasso scad group",
            "fdp",
            ("0.74", "0.92"),
            "Real predictors competing selectors",
        ),
    ):
        methods = methods.split()
        endpoints(
            "Section 6.2" if t == 12 else "Section 5.4",
            scope + " " + metric,
            pair,
            [source_value(ledger, t, m, metric).get("measured") for m in methods],
            full(ledger, *((study, m) for m in methods)),
        )
    omega = [f"omega-{w:02d}-{s}" for w in (0, 1, 3, 12, 30) for s in range(2 if w else 1)]
    endpoints(
        "Section 5.4",
        "Prior weight FPR",
        ("0.003", "0.005"),
        [ledger.details["weight"].get(m, {}).get("fpr") for m in omega],
        full(ledger, *(("sweep", m) for m in omega)),
    )
    for w, target in ((0, "0.795"), (30, "0.895")):
        methods = [f"omega-{w:02d}-{s}" for s in range(2 if w else 1)]
        vals = [source_value(ledger, 6, m, "auprc").get("measured") for m in methods]
        add(
            "Section 5.4",
            f"Prior weight {w / 100} seed-mean AUPRC",
            target,
            mean(vals) if None not in vals else None,
            full(ledger, *(("sweep", m) for m in methods)),
        )

    def super_rmse(m):
        a = filtered(ledger.get("response", m), source="superconduct")
        return mean(col(a, "rmse"))

    add(
        "Section 6.2",
        "Superconduct large RMSE",
        "0.59",
        super_rmse("large"),
        full(ledger, ("response", "large")),
    )
    methods = ("lasso", "scad", "group", "lassonet")
    endpoints(
        "Section 6.2",
        "Superconduct penalized and neural RMSE",
        ("0.64", "0.67"),
        [super_rmse(m) for m in methods],
        full(ledger, *(("response", m) for m in methods)),
    )
    for m, pair in (("large", ("1", "4")), ("lasso", ("15", "35"))):
        sel = [
            mean(col(filtered(ledger.get("response", m), source="superconduct", n=n), "selected"))
            for n in (100, 300)
        ]
        endpoints(
            "Section 6.2",
            f"Superconduct {m} mean selection size across n",
            pair,
            sel,
            full(ledger, ("response", m)),
        )
    for methods, pair, label in (
        (MODELS, ("30", "33"), "SelectPFN"),
        (("lasso", "scad", "lassonet"), ("22", "25"), "Lasso, SCAD and LassoNet"),
    ):
        ratios = [source_value(ledger, 13, m, "tab_ratio").get("measured") for m in methods]
        endpoints(
            "Section 6.2",
            label + " excess RMSE (%)",
            pair,
            [100 * (v - 1) if v is not None else None for v in ratios],
            full(ledger, *(("response", m) for m in (*methods, "tab_all"))),
        )
    return rows


def figures(ledger, ref):
    """Align estimates by experimental identity before comparing plot coordinates."""
    with (ref / "markers.csv").open(newline="") as fp:
        records = list(csv.DictReader(fp))
    output = []
    j = 0
    curves = defaultdict(list)
    for m in ledger.methods("sweep"):
        if not m.startswith("omega-"):
            continue
        w = int(m.split("-")[1])
        for r in ledger.get("sweep", m):
            curves[w, r["snr"] * r["n"]].append(r["hit34"])
    for r in records:
        i = int(r["figure"])
        panel, m, x = r["panel"], r["series"], r["x"]
        source = ()
        y = lo = hi = None
        st = "missing"
        refx = x if i == 1 else float(x)
        actual_x = refx
        if i == 1:
            el = source_value(ledger, 16, x, m)
            y = el.get("measured")
            lo = source_value(ledger, 16, x, m, "lo").get("measured")
            hi = source_value(ledger, 16, x, m, "hi").get("measured")
            st = el.get("coverage", "missing")
        if i == 2:
            d = ledger.details["interaction"].get(m + "/" + x, {})
            source = (("support", m),)
            y = d.get("estimate")
            lo, hi = d.get("lo"), d.get("hi")
        if i == 3:
            if panel == "pooled":
                w = round(float(m) * 100)
                # The study grid is discrete. Use its nearest product, not the
                # reference axis as an estimate for the newly computed statistic.
                nsnr = min(
                    {a * b for a in (100, 200, 300, 500, 800, 1000) for b in (1, 2, 5, 10, 20)},
                    key=lambda z: abs(z * SIN_K2 / C_VAR - float(x)),
                )
                actual_x = nsnr * SIN_K2 / C_VAR
                y = mean(curves[w, nsnr])
                source = tuple(("sweep", f"omega-{w:02d}-{s}") for s in range(2 if w else 1))
            else:
                w = round(float(x) * 100)
                model = f"omega-{w:02d}-{m[-1]}"
                y = source_value(ledger, 6, model, "det_" + panel.split("_")[0]).get("measured")
                source = (("sweep", model),)
        if i == 4:
            refx += 0.006 if m == "main-0" else -0.006
            p = ledger.details["calibration"].get(m, {}).get("reliability", [])
            b = next((z for z in p if z["bin"] == int(refx * 10)), {})
            y = b.get("y")
            lo, hi = b.get("lo"), b.get("hi")
            actual_x = b.get("x")
            source = (("calibration", m),)
        if i == 5:
            k = panel + "_" + str(round(float(x) * 100))
            name = "big-exact-" + m
            el = source_value(ledger, 10, name, k)
            y = el.get("measured")
            se = source_value(ledger, 10, name, k, "se").get("measured")
            if se is not None:
                lo, hi = y - 2 * se, y + 2 * se
            st = el.get("coverage", "missing")
        if i == 6:
            toy = ledger.details.get("toy", {})
            y = toy.get("threshold", [None] * 7)[j]
            actual_x = toy.get("L", [None] * 7)[j]
            source = (("numerics", "toy"),)
            j += 1
        if source:
            st = full(ledger, *source)
            if st == "missing" and y is not None:
                st = "partial"
        output.append(
            dict(
                figure=i,
                panel=panel,
                series=m,
                paper_x=refx,
                paper_y=float(r["y"]),
                paper_lo=r["lo"],
                paper_hi=r["hi"],
                measured_x=actual_x if y is not None else None,
                measured_y=y,
                measured_lo=lo,
                measured_hi=hi,
                difference=None if y is None else y - float(r["y"]),
                coverage=st if y is not None else "missing",
            )
        )
    return output
