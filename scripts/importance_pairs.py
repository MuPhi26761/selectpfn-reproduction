"""Reconcile the balanced TabPFN importance trials with the two standard fits.

The permutation run uses one estimator and the SHAP run uses eight. Keep
both panels separate from the full-size comparisons and Holm families.
"""

from __future__ import annotations

import json
import math

import numpy as np

from scripts.budget_panel import selected
from selectpfn.data import grid, seed
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap, signed

TABLE = "importance_pairs.csv"
MODEL = "main-0"


def plan():
    return {
        "main": dict(table=15, method="tab_perm", cases=144, ensemble=1, target=1440),
        "low": dict(table=20, method="tab_shap", cases=48, ensemble=8, target=960),
    }


def records(root, study, method, step, cases):
    spec = plan()[study]
    control = method == spec["method"]
    header, data = selected(root, study, method, cases, strict=control)
    if not header or list(data) != list(cases) or len(data) != spec["cases"]:
        raise ValueError(f"Missing balanced first replicate for {study}/{method}")
    if control:
        expected = dict(
            method=method,
            study=study,
            options={},
            ensemble=spec["ensemble"],
            device="mlx",
            precision="fp32",
        )
        if header != expected or step is not None:
            raise ValueError("Different TabPFN importance protocol")
    elif (
        step not in (4000, 80000)
        or method != MODEL
        or header["step"] != step
        or header["config"]["seed"] != 0
        or header["full_schedule"] is not (step == 80000)
        or len(header["sha256"]) != 64
    ):
        raise ValueError("Different SelectPFN training schedule")
    rows = {k: json.loads(v) for k, v in data.items()}
    for k, row in rows.items():
        if (
            row["method"] != method
            or not row["fingerprint"]
            or not 0 <= row["auprc"] <= 1
            or any(row[field] != v for field, v in cases[k].items())
        ):
            raise ValueError(f"Invalid importance record for {k}")
        if control:
            if (
                row["method_seed"] != str(seed(k, method) % (2**31 - 1))
                or row["backend"] != "mlx"
                or row["precision"] != "fp32"
            ):
                raise ValueError(f"Different importance seed or backend for {k}")
        elif row["step"] != step or row["model"] != header["sha256"][:16]:
            raise ValueError(f"Different SelectPFN weights for {k}")
    return header, rows


def compare(study, reference, reduced, standard):
    spec = plan()[study]
    if (
        len(reference) != spec["cases"]
        or reference.keys() != reduced.keys()
        or reference.keys() != standard.keys()
    ):
        raise ValueError("Different importance panels")
    for k, ref in reference.items():
        a, b = reduced[k], standard[k]
        if (
            ref["fingerprint"] != a["fingerprint"]
            or a["fingerprint"] != b["fingerprint"]
            or a["active"] != b["active"]
        ):
            raise ValueError(f"Different simulation or active variables at {k}")
    for step, rows in [(4000, reduced), (80000, standard)]:
        for design in ("all", *"ABCD"):
            keys = sorted(k for k in reference if design == "all" or reference[k]["design"] == design)
            if len(keys) != spec["cases"] // (1 if design == "all" else 4):
                raise ValueError("Unbalanced importance grid")
            x = np.array([rows[k]["auprc"] for k in keys])
            y = np.array([reference[k]["auprc"] for k in keys])
            d = x - y
            rng = (spec["table"], MODEL + "-vs-" + spec["method"], "delta")
            yield dict(
                study=study,
                table=spec["table"],
                step=step,
                method=spec["method"],
                ensemble=spec["ensemble"],
                design=design,
                cases=len(keys),
                target=spec["target"] // (1 if design == "all" else 4),
                selectpfn=float(x.mean()),
                tabpfn=float(y.mean()),
                wins=int(sum(d > 0)),
                ties=int(sum(d == 0)),
                losses=int(sum(d < 0)),
                **bootstrap(d, rng if design == "all" else (*rng, design)),
                wilcoxon_p=signed(d) if design == "all" else None,
            )


def evaluate(primary, budget, out):
    counts, records_out, identities = [], [], {}
    for study, spec in plan().items():
        cases = {c.key: c.metadata() for c in grid(study, 1)}
        _, reference = records(budget, study, spec["method"], None, cases)
        a, reduced = records(budget, study, MODEL, 4000, cases)
        b, standard = records(primary, study, MODEL, 80000, cases)
        for h in (a, b):
            if identities.setdefault(h["step"], h["sha256"]) != h["sha256"] or a["sha256"] == b["sha256"]:
                raise ValueError("Inconsistent importance comparison checkpoints")
        for row in compare(study, reference, reduced, standard):
            records_out.append(dict(row, sha256=identities[row["step"]]))
        counts.append(
            dict(panel="importance_" + study, cases=len(cases), planned=spec["target"], complete=False)
        )
    write_csv(out / TABLE, records_out)
    return counts


def summaries(rows, primary, budget):
    """Reconcile the balanced trials with the report rows that use those exact pairs."""
    data = {(r["study"], int(r["step"]), r["design"]): r for r in rows}
    expected = {(s, step, g) for s in plan() for step in (4000, 80000) for g in ("all", *"ABCD")}
    if set(data) != expected or len(data) != len(rows):
        raise ValueError("Incomplete importance comparison")
    weights = {}
    for (study, step, design), r in data.items():
        spec = plan()[study]
        groups = 1 if design == "all" else 4
        x, y, d, lo, hi = [float(r[k]) for k in ("selectpfn", "tabpfn", "estimate", "lo", "hi")]
        counts = [int(r[k]) for k in ("wins", "ties", "losses")]
        if (
            int(r["table"]) != spec["table"]
            or r["method"] != spec["method"]
            or int(r["ensemble"]) != spec["ensemble"]
            or int(r["cases"]) * groups != spec["cases"]
            or int(r["target"]) * groups != spec["target"]
            or min(counts) < 0
            or sum(counts) != int(r["cases"])
            or not (0 <= x <= 1 and 0 <= y <= 1 and -1 <= lo <= hi <= 1)
            or not math.isclose(x - y, d, abs_tol=1e-14)
            or len(r["sha256"]) != 64
            or weights.setdefault(step, r["sha256"]) != r["sha256"]
            or y != float(data[study, 4000, design]["tabpfn"])
        ):
            raise ValueError("Inconsistent importance results or training identity")
    if weights[4000] == weights[80000]:
        raise ValueError("Distinct training schedules need separate weights")
    output = []
    for s, spec in plan().items():
        for step, report in [(4000, budget), (80000, primary)]:
            row = data[s, step, "all"]
            for k in ("selectpfn", "tabpfn", "wins", "ties", "losses"):
                total = math.fsum(float(data[s, step, g][k]) for g in "ABCD")
                if k in ("selectpfn", "tabpfn"):
                    total /= 4
                if not math.isclose(total, float(row[k]), abs_tol=1e-14):
                    raise ValueError("Importance results disagree with the four designs")
            targets = [
                r
                for r in report
                if int(r["table"]) == spec["table"] and r["row"] == MODEL + "-vs-" + spec["method"]
            ]
            found = {(r["metric"], r["statistic"]): r for r in targets}
            if len(found) != len(targets) or ("delta", "estimate") not in found:
                raise ValueError("Missing or repeated TabPFN reference")
            delta = found["delta", "estimate"]
            if int(delta["expected"]) != spec["target"]:
                raise ValueError("Different paper sample size")
            # The primary report uses eight estimators on its own available prefix.
            if step == 4000 or (spec["ensemble"] == 8 and int(delta["available"]) == spec["cases"]):
                for key, statistic in [
                    ("estimate", ("delta", "estimate")),
                    ("lo", ("delta", "lo")),
                    ("hi", ("delta", "hi")),
                    ("wilcoxon_p", ("p", "estimate")),
                ]:
                    check = found.get(statistic)
                    if (
                        check is None
                        or int(check["available"]) != spec["cases"]
                        or not math.isclose(float(check["measured"]), float(row[key]), rel_tol=1e-12)
                    ):
                        raise ValueError("Paired estimates disagree with the registered comparison")
            output.append((row, delta["published"]))
    return output
