"""Audit scale extrapolation without deleting or winsorizing any benchmark case."""

from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.data import dataset, grid
from selectpfn.report import write_csv
from selectpfn.statistics import paired


def audit():
    root = Path("results/response")
    dest = Path("results/sensitivity")
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for case in grid("response"):
        d = dataset(case)
        inside = np.abs(d.X)
        held = np.abs(d.test)
        records.append(
            dict(
                key=case.key,
                source=case.source,
                n=case.n,
                p=d.null_start,
                query=len(d.test),
                fingerprint=d.fingerprint(),
                test_fingerprint=d.test_fingerprint(),
                max_train=float(inside.max()),
                max_test=float(held.max()),
                max_response=float(abs(d.ytest).max()),
                beyond_4=int((held > 4).sum()),
                beyond_10=int((held > 10).sum()),
                beyond_100=int((held > 100).sum()),
                outside_train=int(((d.test < d.X.min(0)) | (d.test > d.X.max(0))).sum()),
            )
        )
    write_csv(dest / "response_ranges.csv", records)
    areas = []
    for source in sorted({r["source"] for r in records}):
        rows = [r for r in records if r["source"] == source]
        maximum = max(r["max_test"] for r in rows)
        areas.append(
            dict(
                source=source,
                count=len(rows),
                median_max_test=float(np.median([r["max_test"] for r in rows])),
                max_test=maximum,
                over_10=sum(int(r["beyond_10"] > 0) for r in rows),
                over_100=sum(int(r["beyond_100"] > 0) for r in rows),
            )
        )
    write_csv(dest / "response_by_source.csv", areas)
    for row in areas:
        print(row, flush=True)
    influence(root, dest, records)


def influence(root, dest, records):
    base = list(parts(root / "tab_all.jsonl"))
    extremes = {r["key"] for r in records if int(r["beyond_100"]) > 0}
    impact = []
    for file in sorted(root.glob("*.jsonl")):
        rows = list(parts(file))
        if not rows:
            continue
        matched = list(paired(rows, records))
        assert len(matched) == len(rows)
        if file.stem == "tab_all":
            continue
        pairs = list(paired(rows, base))
        if len(pairs) < 2:
            continue
        # The paper estimator is a geometric mean. Show how strongly a single
        # setting can change that quantity, preserving every original case.
        logs = np.log([r["rmse"] / b["rmse"] for r, b in pairs])
        all_ratio = np.exp(logs.mean())
        loo = np.exp((logs.sum() - logs) / (len(logs) - 1))
        worst = int(np.argmax(np.abs(loo - all_ratio)))
        impact.append(
            dict(
                method=file.stem,
                count=len(pairs),
                above_100=sum(r["key"] in extremes for r, b in pairs),
                geometric_ratio=all_ratio,
                leave_one_min=float(loo.min()),
                leave_one_max=float(loo.max()),
                largest_effect_key=pairs[worst][0]["key"],
                extreme=pairs[worst][0]["key"] in extremes,
                change=float(loo[worst] - all_ratio),
            )
        )
    write_csv(dest / "response_influence.csv", impact)


if __name__ == "__main__":
    audit()
