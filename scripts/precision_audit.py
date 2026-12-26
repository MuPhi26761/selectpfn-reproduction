"""Independent check of precision effects and two definitions of PR area."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, precision_recall_curve

from selectpfn.bench import parts
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap


def metrics(values, active):
    values = np.asarray(values, float)
    truth = np.zeros_like(values, int)
    truth[active] = 1
    order = np.argsort(-values, kind="stable")
    lengths = np.r_[np.flatnonzero(np.diff(values[order])) + 1, len(values)]
    successes = truth[order].cumsum()[lengths - 1]
    precision = successes / lengths
    recall = successes / len(active)
    step = np.diff(np.r_[0.0, recall])
    ap = float(step @ precision)
    linear = float(step @ (precision + np.r_[1.0, precision[:-1]]) * 0.5)
    skp, skr, _ = precision_recall_curve(truth, values)
    if abs(linear - auc(skr, skp)) > 1.0e-12:
        raise AssertionError("Cumulative area disagrees with scikit-learn")
    return ap, linear


def compare(folder, cpu_rows):
    specs = json.loads((folder / "config.json").read_text())
    records = list(parts(folder / "rows.jsonl"))
    if not records or len(records) % 192:
        raise ValueError("Expected complete panels of 192 paired runs")
    reps = len(records) // 192
    keys = {c.key for s in ("low", "main") for c in grid(s, reps)}
    if keys != {r["key"] for r in records}:
        raise ValueError("Unexpected case ids")
    cpu = {}
    if cpu_rows:
        meta = json.loads(cpu_rows.with_suffix(".meta.json").read_text())
        for k in ("sha256", "step"):
            if meta[k] != specs["fp32"][k]:
                raise ValueError("CPU and accelerated weights differ")
        cpu = {r["key"]: r for r in parts(cpu_rows)}
    summary = []
    paired = []
    for r in records:
        v = dict(study=r["study"], key=r["key"], p=r["p"], n=r["n"])
        for f in ("bf16", "fp32"):
            ap, linear = metrics(r[f]["q"], r["active"])
            if abs(r[f]["auprc"] - ap) > 1.0e-12:
                raise ValueError("AP mismatch")
            v[f + "_ap"] = ap
            v[f + "_linear"] = linear
            v[f + "_random"] = r[f]["random_order"]
        if r["key"] in cpu:
            a = cpu[r["key"]]
            if a["fingerprint"] != r["fingerprint"] or a["active"] != r["active"]:
                raise ValueError("CPU split differs")
            x = np.array(a["q"])
            y = np.array(r["fp32"]["q"])
            v["cpu_ap"] = a["auprc"]
            v["max_abs_cpu_gap"] = float(np.abs(x - y).max())
            v["cpu_changed"] = int(np.count_nonzero((x > 0.5) != (y > 0.5)))
        else:
            v.update(cpu_ap=None, max_abs_cpu_gap=None, cpu_changed=None)
        paired.append(v)
    write_csv(folder / "areas.csv", paired)
    checks = []
    for group in ("low", "main"):
        subset = [r for r in paired if r["study"] == group]
        for x, y in (
            ("fp32_ap", "fp32_linear"),
            ("bf16_ap", "bf16_linear"),
            ("fp32_ap", "bf16_ap"),
            ("fp32_linear", "bf16_linear"),
            ("fp32_ap", "fp32_random"),
            ("bf16_ap", "bf16_random"),
            ("cpu_ap", "fp32_ap"),
        ):
            pairs = [(r[x], r[y]) for r in subset if r[x] is not None and r[y] is not None]
            if not pairs:
                continue
            left, right = np.asarray(pairs).T
            ci = bootstrap(right - left, ("auc_precision", group, x, y))
            checks.append(
                dict(
                    study=group,
                    left=x,
                    right=y,
                    n=len(pairs),
                    mean_left=float(left.mean()),
                    mean_right=float(right.mean()),
                    difference=ci["estimate"],
                    lo=ci.get("lo"),
                    hi=ci.get("hi"),
                )
            )
    write_csv(folder / "integration.csv", checks)
    if cpu:
        matches = [r for r in paired if r["cpu_ap"] is not None]
        if len(matches) != len(cpu):
            raise ValueError("Reference CPU panel not covered")
        summary = dict(
            cases=len(cpu),
            sha256=specs["fp32"]["sha256"],
            max_pip_change=max(r["max_abs_cpu_gap"] for r in matches),
            decision_changes=sum(r["cpu_changed"] for r in matches),
            max_ap_change=max(abs(r["fp32_ap"] - r["cpu_ap"]) for r in matches),
        )
        (folder / "cpu.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in checks:
        if row["left"] == "fp32_ap":
            print(
                row["study"],
                row["right"],
                *[round(row[k], 6) for k in ("mean_left", "mean_right", "lo", "hi")],
            )
    print("CPU", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cpu-rows", type=Path)
    compare(**vars(p.parse_args()))
