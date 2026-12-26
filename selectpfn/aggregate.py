"""Recompute the paper estimands from the independent experiment records alone."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .bench import parts
from .data import REAL, seed
from .numerics import C_VAR, NUMERIC_N, SIN_K2, t50_ci, toy_results
from .statistics import bootstrap, calibration, gp_comparison, holm, paired, signed, strata

MODELS = ("main-0", "large")
SEEDS = ("main-0", "main-1", "main-2")
N = {
    "main": 7200,
    "low": 2400,
    "prediction": 7200,
    "support": 9720,
    "support_predict": 9720,
    "sweep": 3000,
    "response": 350,
    "known": 1400,
    "calibration": 10000,
    "knockoff": 9600,
    "sign": 20,
    "gp": 2000,
}
CONTROLS = "dart bart lasso enet scad mcp dc hsic gpard group lassonet sparse tab_perm".split()
PAIRS = {
    15: list(itertools.product(MODELS, CONTROLS)) + [("large", "main-0")],
    20: list(itertools.product(MODELS, ("linear", "tab_shap", "dart", "lasso"))),
}


def expected(study, method):
    if study == "numerics":
        return NUMERIC_N[method]
    return dict(tab_shap=960, tab_perm=1440).get(method, N[study])


def filtered(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def col(rows, k):
    return [r[k] for r in rows if k in r]


def mean(x):
    return float(np.mean(x)) if len(x) else None


class Ledger:
    def __init__(self, root, draws=2000, bins=10, controls_root=None, family_panel=None):
        if family_panel not in (None, "core", "balanced", "paper"):
            raise ValueError("Unknown testing panel")
        self.family_panel = family_panel
        self.root = Path(root)
        self.controls_root = Path(controls_root) if controls_root is not None else None
        self.draws = draws
        self.bins = bins
        self.data = {}
        self.status = {}
        self.entries = {}
        self.details = {}
        self._read()

    def _read(self):
        for study in (*N, "numerics"):
            by_method = defaultdict(list)
            for path in sorted((self.root / study).glob("*.jsonl")):
                by_method[path.name.split(".")[0]].append(path)
            # Reuse the same classical and exact controls for separate model
            # schedules, without copying files or importing a different network.
            if self.controls_root is not None:
                from .bench import STUDIES as BASELINES

                allowed = set(BASELINES.get(study, "").split())
                if study == "numerics":
                    allowed.update(NUMERIC_N)
                if study == "knockoff":
                    allowed.update(("rf", "lasso"))
                for path in sorted((self.controls_root / study).glob("*.jsonl")):
                    name = path.name.split(".")[0]
                    if name not in allowed:
                        continue
                    if by_method[name] and by_method[name][0].parent != path.parent:
                        raise ValueError(
                            f"Two sources of {study}/{name}. Use distinct controls and model folders."
                        )
                    by_method[name].append(path)
            for method, files in by_method.items():
                rows = {}
                profile = None
                device = set()
                for path in files:
                    spec = path.with_suffix(".meta.json")
                    meta = json.loads(spec.read_text()) if spec.exists() else {}
                    spec_keys = (
                        "sha256",
                        "step",
                        "precision",
                        "draws",
                        "ensemble",
                        "options",
                        "full_schedule",
                        "packed",
                        "tasks",
                        "cells",
                    )
                    sig = {k: meta.get(k) for k in spec_keys}
                    if profile is not None and sig != profile:
                        raise ValueError(f"Incompatible shards for {study}/{method}")
                    profile = sig
                    if meta.get("device"):
                        device.add(meta["device"])
                    for r in parts(path):
                        k = r["key"]
                        if k in rows:
                            raise ValueError(f"Duplicated {study}/{method}/{k}. Use nonoverlapping shards.")
                        if r.get("method", method) != method:
                            raise ValueError(f"Method mismatch at {path}")
                        if r.get("model") and r["model"] != (meta.get("sha256") or "")[:16]:
                            raise ValueError(f"Model identity mismatch at {path}")
                        # Free per-column information that is no longer needed.
                        if study != "calibration":
                            r.pop("q", None)
                        r.pop("w", None)
                        # Compare the sets selected on each identical main dataset across seeds.
                        if study != "main" or method not in SEEDS:
                            r.pop("indices", None)
                        rows[k] = r
                held = [rows[k] for k in sorted(rows)]
                self.data[study, method] = held
                total = expected(study, method)
                pilot = profile.get("full_schedule") is False or profile.get("draws") not in (None, 64)
                pilot = pilot or profile.get("ensemble") not in (None, 8) or bool(profile.get("options"))
                self.status[study, method] = dict(
                    study=study,
                    method=method,
                    records=len(held),
                    expected=total,
                    reduced=pilot,
                    devices=sorted(device),
                    source="controls" if files[0].parent.parent != self.root else "primary",
                    **profile,
                )

    def get(self, study, m):
        return self.data.get((study, m), [])

    def methods(self, study):
        return sorted(m for st, m in self.data if st == study)

    def put(self, t, r, k, v, n, target, *sources):
        if v is None or n == 0:
            return
        if not isinstance(v, dict):
            v = {"estimate": v}
        reduced = any(self.status.get(item, {}).get("reduced", False) for item in sources)
        for stat, value in v.items():
            if value is None:
                continue
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                continue
            state = (
                "partial"
                if n < target
                else "excess"
                if n > target
                else "reduced"
                if reduced
                else "complete"
            )
            self.entries[t, r, k, stat] = dict(
                measured=value, n=int(n), expected=int(target), coverage=state, reduced=bool(reduced)
            )

    def avg(self, t, r, k, vals, target, *sources, ci=False, geo=False, id=None, n=None):
        if not len(vals):
            return
        stats = bootstrap(vals, id or (t, r, k), self.draws if ci else 0, geo)
        self.put(t, r, k, stats, n or len(vals), target, *sources)
        return stats

    def simple(self):
        for study, t, fields in (
            ("main", 1, "auprc auroc tpr fdp exact"),
            ("low", 3, "auprc tpr fdp"),
            ("known", 12, "auprc fdp"),
            ("response", 13, "selected nulls null_share"),
        ):
            for m in self.methods(study):
                src = (study, m)
                rows = self.get(*src)
                n = expected(study, m)
                self.put(t, m, "count", len(rows), len(rows), n, src)
                for k in fields.split():
                    self.avg(t, m, k, col(rows, k), n, src, ci=k not in ("selected", "nulls"))
                if t in (1, 3):
                    for d in "ABCD":
                        a = col(filtered(rows, design=d), "auprc")
                        if t == 1:
                            self.avg(16, d, m, a, n // 4, src, ci=True)
                        else:
                            self.avg(t, m, d, a, n // 4, src)
                if t == 12:
                    for name in REAL:
                        count = 200 if name == "tecator" else 400
                        self.avg(t, m, name, col(filtered(rows, source=name), "auprc"), count, src)
                if t == 13 and m != "tab_all":
                    tab = ("response", "tab_all")
                    vals = [a["rmse"] / b["rmse"] for a, b in paired(rows, self.get(*tab))]
                    self.avg(t, m, "tab_ratio", vals, n, src, tab, ci=True, geo=True)
        for m in ("main-0", "ablation"):
            src = ("main", m)
            rows = self.get(*src)
            self.avg(5, m, "auprc", col(rows, "auprc"), 7200, src, ci=True, id=(1, m, "auprc"))
            self.avg(5, m, "C", col(filtered(rows, design="C"), "auprc"), 1800, src)
            src = ("low", m)
            self.avg(5, m, "low_C", col(filtered(self.get(*src), design="C"), "auprc"), 600, src)
            src = ("support", m)
            rows = filtered(self.get(*src), design="C", n=800)
            for k in ("hit34", "exact"):
                self.avg(5, m, k, col(rows, k), 540, src)

    def panel_complete(self, study, methods):
        """A smaller Holm family requires every planned key for every method.

        The hypotheses stay fixed. Only the preselected datasets can be fewer.
        The table retains original denominators for full-scale comparisons.
        """
        if self.family_panel not in ("core", "balanced"):
            return False
        from .budget import control_panel, repetitions
        from .data import grid

        keys = {}
        for method in set(methods):
            sub, panel = control_panel(study, method, self.family_panel)
            reps = repetitions(sub, panel)
            if reps not in keys:
                keys[reps] = {c.key for c in grid(study, reps)}
            rows = self.get(study, method)
            if len(rows) != len(keys[reps]) or {r["key"] for r in rows} != keys[reps]:
                return False
        return True

    def deltas(self):
        for t, comparisons in PAIRS.items():
            study = "main" if t == 15 else "low"
            ps = {}
            provenance = {}
            valid = True
            for m, v in comparisons:
                r = m + "-vs-" + v
                sm, sv = (study, m), (study, v)
                vals = [x["auprc"] - y["auprc"] for x, y in paired(self.get(*sm), self.get(*sv))]
                target = min(expected(*sm), expected(*sv))
                valid = valid and len(vals) == target
                if not vals:
                    continue
                args = len(vals), target, sm, sv
                provenance[r] = args
                self.put(t, r, "count", len(vals), *args)
                self.avg(t, r, "delta", vals, target, sm, sv, ci=True)
                ps[r] = signed(vals)
                self.put(t, r, "p", ps[r], *args)
            # Holm correction only when the entire family is available.
            if valid or self.panel_complete(study, itertools.chain.from_iterable(comparisons)):
                for r, p in holm(ps).items():
                    self.put(
                        t, r, "holm", p, *provenance[r], *((study, m) for pair in comparisons for m in pair)
                    )
            if t == 15:
                for key, val in list(self.entries.items()):
                    if key[0] == 15 and key[1].startswith("large-vs-"):
                        self.entries[(2, *key[1:])] = val.copy()
        gain = [
            a["auprc"] - b["auprc"]
            for a, b in paired(self.get("main", "main-0"), self.get("main", "ablation"))
        ]
        if gain:
            self.details["prior_gain"] = {**bootstrap(gain, "gain", self.draws), "n": len(gain)}

    def support(self):
        detail = {}
        for m in (*MODELS, "ols", "ablation", "main-1", "main-2"):
            src = ("support", m)
            rows = self.get(*src)
            pred = ("support_predict", m)
            tests = self.get(*pred)
            if not rows and not tests:
                continue
            for d, n in itertools.product(["A", "B", "C", "D", "L", "L10"], [100, 300, 800]):
                r = f"{d}-{n}"
                sub = filtered(rows, design=d, n=n)
                if m == "ols":
                    self.avg(19, r, "ols", col(sub, "ratio_noise"), 540, src, geo=True)
                    continue
                for k in ("exact", "fnr", "fpr"):
                    a = col(sub, k)
                    self.avg(18, r, m + "_" + k, a, 540, src)
                    if d in ("C", "D", "L10") and n >= 300 and k != "fpr":
                        self.avg(4, r, m + "_" + k, a, 540, src)
                if d == "C" and sub:
                    rec = bootstrap(col(sub, "hit34"), ("detect", m, n), self.draws)
                    snr1 = filtered(sub, snr=1)
                    detail[f"{m}/{n}"] = dict(
                        n=len(sub),
                        **rec,
                        hit5_snr1=mean(col(snr1, "hit5")),
                        hit34_snr1=mean(col(snr1, "hit34")),
                        hit12=mean(col(sub, "hit12")),
                        hit3=mean(col(sub, "hit3")),
                        hit4=mean(col(sub, "hit4")),
                    )
                b = filtered(tests, design=d, n=n)
                self.avg(19, r, m + "_bma", col(b, "ratio_noise"), 540, pred, geo=True)
                self.avg(19, r, m + "_oracle", col(b, "oracle_noise"), 540, pred, geo=True)
        self.details["interaction"] = detail

    def sweep(self):
        curves = {}
        for m in self.methods("sweep"):
            src = ("sweep", m)
            rows = self.get(*src)
            if not rows:
                continue
            self.avg(6, m, "auprc", col(rows, "auprc"), 3000, src)
            agg = defaultdict(list)
            for row in rows:
                agg[row["n"] * row["snr"]].append(row["hit34"])
            curves[m] = dict(
                fpr=mean(col(rows, "fpr")),
                cells=[dict(x=z * SIN_K2 / C_VAR, y=mean(v), n=len(v)) for z, v in sorted(agg.items())],
            )
            for n, s in [(800, 5), (1000, 20)]:
                self.avg(6, m, "det_" + str(n), col(filtered(rows, n=n, snr=s), "hit34"), 100, src)
            for k, k2 in [("34", SIN_K2), ("12", 1.0)]:
                index = np.array([r["n"] * r["snr"] * k2 / C_VAR for r in rows])
                if len(np.unique(index)) < 2:
                    continue
                t, lo, hi = t50_ci(index, col(rows, "hit" + k), seed("threshold", m, k), self.draws)
                if t == "below":
                    t = f"<{round(index.min())}"
                self.put(6, m, "t50_" + k, dict(estimate=t, lo=lo, hi=hi), len(rows), 3000, src)
        self.details["weight"] = curves

    def calibration(self):
        estimates = {}
        for m in self.methods("calibration"):
            src = ("calibration", m)
            rows = self.get(*src)
            if not rows:
                continue
            z = calibration(rows, self.bins)
            estimates[m] = z
            args = (len(rows), 10000, src)
            for k in ("ece", "deviation", "auprc"):
                self.put(8, m, k, z["summary"][k], *args)
            self.put(
                8,
                m,
                "within",
                dict(estimate=z["summary"]["within"], denominator=z["summary"]["observable"]),
                *args,
            )
            for label, res in z["groups"].items():
                self.put(17, label, m, res["deviation"], *args)
                if m == "main-0" or (17, label, "pairs", "estimate") not in self.entries:
                    self.put(17, label, "pairs", res["pairs"], *args)
        self.details["calibration"] = estimates
        meta = self.get("numerics", "meta")
        if meta:
            ids = {r["key"]: r for r in meta}
            totals = Counter()
            for record in meta:
                for label in strata(record):
                    totals[label] += record["p"]
            for m in self.methods("calibration"):
                for r in self.get("calibration", m):
                    if r["key"] in ids and any(
                        r[k] != ids[r["key"]][k] for k in ("active", "dep", "p", "n", "family", "snr")
                    ):
                        raise ValueError(f"Unpaired held-out task {r['key']}")
            self.details["meta"] = dict(
                tasks=len(meta), pairs=sum(r["p"] for r in meta), strata=dict(totals)
            )
            for k, v in totals.items():
                if self.entries.get((17, k, "pairs", "estimate"), {}).get("n", 0) <= len(meta):
                    self.put(17, k, "pairs", v, len(meta), 10000, ("numerics", "meta"))

    def gp(self):
        ref = ("numerics", "gp")
        base = self.get(*ref)
        if not base:
            return
        extra = {}
        for m in ("gp-25k", "gp-100k", "gp-large", "dart", "gpard"):
            source = ("numerics" if m in ("dart", "gpard") else "gp", m)
            rows = self.get(*source)
            if not rows:
                continue
            values, extra[m] = gp_comparison(base, rows, m)
            n = len(values["agreement"])
            for k, d in values.items():
                self.avg(7, m, k, d, 2000, ref, source, n=n, ci=m.startswith("gp") and k != "nll_gap")
            extra[m].update(n=n, no_near_ties=len(values["unambiguous"]))
        self.details["gp"] = extra
        p = np.concatenate([np.asarray(r["pip"]) for r in base])
        self.details["gp_truth"] = dict(
            tasks=len(base),
            variables=len(p),
            fraction_ambiguous=float((abs(p - 0.5) < 0.1).mean()),
            no_tie=float(np.mean([np.all(abs(np.asarray(r["pip"]) - 0.5) >= 0.1) for r in base])),
        )

    def seeds(self):
        for m in SEEDS:
            src = ("main", m)
            rows = self.get(*src)
            for k in ("auprc", "exact"):
                self.avg(11, m, k, col(rows, k), 7200, src)
            self.avg(11, m, "C", col(filtered(rows, design="C"), "auprc"), 1800, src)
            val = self.entries.get((8, m, "ece", "estimate"))
            if val:
                self.entries[11, m, "ece", "estimate"] = val.copy()
            src = ("support", m)
            self.avg(
                11, m, "exact_C800", col(filtered(self.get(*src), design="C", n=800), "exact"), 540, src
            )
        for k in ["auprc", "exact", "C", "ece", "exact_C800"]:
            vals = [self.entries.get((11, m, k, "estimate")) for m in SEEDS]
            if not all(vals):
                continue
            z = [v["measured"] for v in vals]
            stats = dict(estimate=mean(z), sd=float(np.std(z, ddof=1)))
            self.put(
                11,
                "mean",
                k,
                stats,
                sum(v["n"] for v in vals),
                sum(v["expected"] for v in vals),
                *(
                    (
                        "main"
                        if k not in ("ece", "exact_C800")
                        else "calibration"
                        if k == "ece"
                        else "support",
                        m,
                    )
                    for m in SEEDS
                ),
            )

    def prediction(self):
        details = {}

        def group(records):
            settings = defaultdict(list)
            for record in records:
                x = record[0] if isinstance(record, tuple) else record
                key = tuple(x[k] for k in ("design", "n", "p", "rho", "snr"))
                settings[key].append(record)
            return settings

        for m in MODELS:
            source = ("prediction", m)
            tab = ("prediction", "tab_all")
            a = self.get(*source)
            if not a:
                continue
            groups = group(a)

            def ratios(field, base):
                return [np.mean(col(rows, field)) / np.mean(col(rows, base)) for rows in groups.values()]

            self.avg(
                9, m, "mpm_oracle", ratios("mpm_rmse", "oracle_rmse"), 7200, source, n=len(a), geo=True
            )
            self.avg(
                9,
                m,
                "crps",
                [np.mean(col(rows, "crps")) for rows in groups.values()],
                7200,
                source,
                n=len(a),
            )
            details[m] = dict(
                settings=len(groups),
                datasets=len(a),
                bma_oracle=bootstrap(ratios("bma_rmse", "oracle_rmse"), m, 0, True)["estimate"],
            )
            joined = group(paired(a, self.get(*tab)))
            if not joined:
                continue
            bma = []
            oracle = []
            ids = []
            for key, rows in joined.items():
                x, y = zip(*rows)
                bma.append(np.mean(col(x, "bma_rmse")) / np.mean(col(y, "rmse")))
                oracle.append(np.mean(col(x, "oracle_rmse")) / np.mean(col(y, "oracle_rmse")))
                ids.append(key)
            count = sum(map(len, joined.values()))
            self.avg(9, m, "bma_tab", bma, 7200, source, tab, n=count, geo=True, ci=True)
            self.avg(9, m, "oracle_tab_s0", oracle, 7200, source, tab, n=count, geo=True)
            self.put(
                9,
                m,
                "exceed",
                dict(estimate=int(np.sum(np.array(bma) > 1.05)), denominator=len(bma)),
                count,
                7200,
                source,
                tab,
            )
            self.put(9, m, "worst", max(bma), count, 7200, source, tab)
            details[m].update(
                worst_setting=list(ids[int(np.argmax(bma))]),
                paired=count,
                by_setting=[
                    dict(setting=k, bma_tab=float(u), oracle_tab=float(v), datasets=len(joined[k]))
                    for k, u, v in zip(ids, bma, oracle)
                ],
            )
        self.details["prediction"] = details

    def knockoffs(self):
        for m in self.methods("knockoff"):
            source = ("knockoff", m)
            allrows = self.get(*source)
            for g, t in itertools.product(("small", "big"), ("exact", "second")):
                rows = filtered(allrows, group=g, type=t)
                n = 3200 if g == "small" else 1600
                name = "-".join((g, t, m))
                self.put(10, name, "count", len(rows), len(rows), n, source)
                for level in ("10", "20"):
                    key = "fdr_" + level
                    a = col(rows, key)
                    if len(a):
                        res = dict(
                            estimate=mean(a),
                            se=float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None,
                        )
                        self.put(10, name, key, res, len(a), n, source)
                    key = "power_" + level
                    self.avg(10, name, key, col(rows, key), n, source)
        signs = self.get("sign", "knockoff")
        if signs:
            self.details["flip"] = dict(
                n=len(signs),
                exact=max(col(signs, "flip_max")),
                naive=max(col(signs, "naive_max")),
                bit_equal=all(col(signs, "bit_equal")),
            )

    def other(self):
        openml = self.get("numerics", "openml")
        if openml:
            self.details["openml"] = {
                r["source"]: {k: r[k] for k in ("openml", "n", "p", "median_max_abs")} for r in openml
            }
        moments = self.get("numerics", "moments")
        if moments:
            analytic = dict(
                sin_gap=SIN_K2,
                threshold_gap=0.25,
                toy_gap=SIN_K2,
                signal_variance=C_VAR,
                cov_x3_y=0.0,
                cov_x4_y=0.0,
                cov_x5_y=0.0,
                cov_sq_x3_sq_y=2 / 5**1.5,
                cov_sq_x4_sq_y=2 / 5**1.5,
            )
            self.details["moments"] = dict(
                n=sum(col(moments, "n")),
                estimates={
                    k: dict(
                        estimate=mean(col(moments, k)),
                        analytic=a,
                        se=float(np.std(col(moments, k), ddof=1) / np.sqrt(len(moments)))
                        if len(moments) > 1
                        else None,
                    )
                    for k, a in analytic.items()
                },
            )
        toy = self.get("numerics", "toy")
        if len(toy) and len({r["t"] for r in toy}) > 1:
            self.details["toy"] = toy_results(toy)
        audit = self.get("numerics", "audit")
        if audit:
            from scipy.stats import beta

            affected = sum(r["violations"] > 0 for r in audit)
            self.details["audit"] = dict(
                n=len(audit),
                violations=sum(col(audit, "violations")),
                frozen=sum(col(audit, "frozen")),
                affected=affected,
                rate=affected / len(audit),
                affected_families=dict(Counter(r["family"] for r in audit if r["violations"])),
                frozen_tasks=sum(r["frozen"] > 0 for r in audit),
                upper_95=float(beta.ppf(0.95, 1 + affected, len(audit) - affected))
                if affected < len(audit)
                else 1.0,
                families=dict(Counter(col(audit, "family"))),
            )
        times = {}
        for m in ("main-0", "large", "dart"):
            a = col(filtered(self.get("main", m), p=500), "seconds")
            if a:
                times[m] = dict(mean=mean(a), median=float(np.median(a)), n=len(a))
        a = col(filtered(self.get("prediction", "main-0"), p=500), "prediction_seconds")
        if a:
            times["bma"] = dict(mean=mean(a), median=float(np.median(a)), n=len(a))
        self.details["times"] = times
        real = {}
        for m in MODELS:
            for v in ("lassonet", "bart", "dart", "lasso", "scad", "group", "hsic"):
                vals = [
                    x["auprc"] - y["auprc"] for x, y in paired(self.get("known", m), self.get("known", v))
                ]
                if vals:
                    real[m + "-vs-" + v] = dict(delta=mean(vals), p=signed(vals), n=len(vals))
        # Section 6.2 specifies a family of seven comparisons for the large model.
        for m in MODELS:
            family = {k: v for k, v in real.items() if k.startswith(m + "-vs-")}
            if len(family) == 7 and (
                all(v["n"] == 1400 for v in family.values())
                or self.panel_complete("known", [m, *(k.split("-vs-")[1] for k in family)])
            ):
                adj = holm({k: v["p"] for k, v in family.items()})
                for k, v in family.items():
                    v["holm"] = adj[k]
        self.details["known_deltas"] = real

    def calculate(self):
        self.simple()
        self.deltas()
        self.support()
        self.sweep()
        self.calibration()
        self.gp()
        self.seeds()
        self.prediction()
        self.knockoffs()
        self.other()
        return self
