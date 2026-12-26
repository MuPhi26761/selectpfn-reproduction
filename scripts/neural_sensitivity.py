"""Reference architecture controls. Keep the primary results and choice rules fixed."""

import json
import time
from pathlib import Path

import numpy as np

from selectpfn.baselines import fit
from selectpfn.bench import parts, recover
from selectpfn.data import dataset, grid, seed, standardize
from selectpfn.neural_controls import group_path, sun_path
from selectpfn.power import paused
from selectpfn.report import write_csv
from selectpfn.scoring import score
from selectpfn.statistics import bootstrap, paired

ARMS = {"group_deep": "group", "spike_direct": "sparse", "spike_scaled": "sparse"}
METRICS = "auprc auroc tpr fdp exact selected rmse".split()


def evaluate(c):
    d = dataset(c)
    z = standardize(np.vstack([d.X, d.test]), c.n)
    x, test = z[: c.n], z[c.n :]
    y = standardize(d.y)
    records = {base: fit(d, base) for base in ["group", "sparse"]}
    for name, base in ARMS.items():
        s = seed(c.key, base) % (2**31 - 1)
        if name == "group_deep":
            a, chosen, pred, extra = group_path(x, y, test, s)
        else:
            a, chosen, pred, extra = sun_path(x, y, test, s, scaled=name == "spike_scaled")
        pred = pred * d.y.std() + d.y.mean()
        records[name] = score(d, a, chosen, pred, **extra)
    return dict(key=c.key, estimates=records)


def summarize(dest, root=Path("results")):
    table = []
    for study in ("low", "main"):
        raw = list(parts(dest / f"neural_{study}.jsonl"))
        if not raw:
            continue
        for arm in ("group", "sparse", *ARMS):
            base = ARMS.get(arm, arm)
            left = [r["estimates"][arm] for r in raw]
            right = [r["estimates"][base] for r in raw]
            pairs = list(paired(left, right))
            if len(pairs) != len(raw):
                raise ValueError(f"Unpaired arm {arm}")
            if arm == base:
                prev = list(parts(root / study / (arm + ".jsonl")))
                matches = list(paired(left, prev))
                if len(matches) != len(raw):
                    raise ValueError(f"Missing primary scores for {arm}")
                for a, b in matches:
                    for op in METRICS[:-1]:
                        if abs(a[op] - b[op]) >= 1e-10:
                            raise ValueError(f"Different {op} for {arm} on {a['key']}")
            for metric in METRICS:
                diff = [a[metric] - b[metric] for a, b in pairs]
                stats = bootstrap(diff, ("sensitivity", study, arm, metric))
                table.append(
                    dict(
                        study=study,
                        variant=arm,
                        primary=base,
                        n=len(left),
                        metric=metric,
                        mean=np.mean([r[metric] for r in left]),
                        delta=stats["estimate"],
                        lower=stats.get("lo"),
                        upper=stats.get("hi"),
                    )
                )
    write_csv(dest / "neural_summary.csv", table)


def main():
    dest = Path("results/sensitivity")
    dest.mkdir(parents=True, exist_ok=True)
    for study in ("low", "main"):
        target = dest / f"neural_{study}.jsonl"
        recover(target)
        done = {r["key"] for r in parts(target)}
        todo = [c for c in grid(study, 1) if c.key not in done]
        start = time.monotonic()
        with target.open("a", buffering=1) as out:
            for i, c in enumerate(todo, 1):
                out.write(json.dumps(evaluate(c), separators=(",", ":"), allow_nan=False) + "\n")
                if paused(dest) or paused(dest.parent):
                    raise SystemExit(75)
                if i == 1 or i % 5 == 0 or i == len(todo):
                    elapsed = time.monotonic() - start
                    print(
                        study,
                        i,
                        len(todo),
                        round(elapsed, 1),
                        "seconds, left",
                        round(elapsed / i * (len(todo) - i) / 60, 1),
                        "minutes",
                        flush=True,
                    )
        summarize(dest)


if __name__ == "__main__":
    main()
