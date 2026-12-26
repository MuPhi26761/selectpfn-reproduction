"""How does ML-II initialization affect GP-ARD and the Table 7 decision rule?

The reference label is the exact posterior under the specified prior, never a
published aggregate. Fit decisions, including best likelihood, use context only.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from selectpfn.baselines import gp_ard
from selectpfn.bench import parts, recover
from selectpfn.power import paused
from selectpfn.prior import Prior, task_at
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

INITIAL = {"sqrt_p": None, "unit": 1.0, "unit_standardized": 1.0, "half": 0.5, "two": 2.0}


def trial(i):
    task = task_at(i, prior=Prior("gp"), study="exact")
    x, y, n = task.x, task.info["y_raw"], task.n
    outcomes = {}
    for name, length in INITIAL.items():
        z = y[:n]
        center = float(z.mean()) if name == "unit_standardized" else 0.0
        scale = float(z.std()) if name == "unit_standardized" else 1.0
        extras = {}
        ell, mu, var = gp_ard(x[:n], (z - center) / scale, x[n:], initial_length=length, diagnostics=extras)
        var = scale * scale * var
        mu = scale * mu + center
        extras["nll"] += len(z) * math.log(scale)
        extras["masked"] = (ell < 5.0).tolist()
        extras["log_pred"] = float(np.mean(-0.5 * (np.log(2 * np.pi * var) + (y[n:] - mu) ** 2 / var)))
        outcomes[name] = extras
    # Compare four raw-y initializations under the same ML-II objective.
    key = min((k for k in INITIAL if k != "unit_standardized"), key=lambda k: outcomes[k]["nll"])
    outcomes["best_training_likelihood"] = outcomes[key]
    return dict(key=str(i), n=n, p=len(task.mask), best=key, results=outcomes)


def summarize(dest, root=Path("results"), target=Path("output/verification")):
    ref = {r["key"]: r for r in parts(root / "numerics/gp.jsonl")}
    primary = {r["key"]: r for r in parts(root / "numerics/gpard.jsonl")}
    aligned = []
    for r in parts(dest):
        key = r["key"]
        if key in primary:
            p = primary[key]
            s = r["results"]["sqrt_p"]
            if p["mask"] != s["masked"] or abs(float(np.mean(p["log_pred"])) - s["log_pred"]) > 1.0e-7:
                raise ValueError(f"Unable to repeat primary GP-ARD run for task {key}")
        if key in ref:
            a = ref[key]
            pi = np.asarray(a["pip"])
            assert r["n"] == a["n"] and r["p"] == len(pi)
            aligned.append((r, pi > 0.5, np.all(abs(pi - 0.5) >= 0.1), np.mean(a["log_pred"])))
    if not aligned:
        return []
    stats = []
    all_fits = {}
    for name in (*INITIAL, "best_training_likelihood"):
        group = []
        for r, mask, clear, lp in aligned:
            out = r["results"][name]
            hit = int(np.array_equal(out["masked"], mask))
            group.append(
                dict(
                    agreement=hit,
                    unambiguous=hit if clear else None,
                    nll_gap=lp - out["log_pred"],
                    fit_nll=out["nll"],
                    selected=sum(out["masked"]),
                    converged=int(out["converged"]),
                    iterations=out["iterations"],
                )
            )
        all_fits[name] = group
        base = all_fits["sqrt_p"]
        for metric in group[0]:
            pairs = [(u[metric], v[metric]) for u, v in zip(group, base) if v[metric] is not None]
            if not pairs:
                continue
            diff = [x - y for x, y in pairs]
            result = bootstrap(diff, ("ard_sensitivity", metric))
            stats.append(
                dict(
                    method=name,
                    metric=metric,
                    n=len(pairs),
                    average=float(np.mean([x for x, y in pairs])),
                    change=result["estimate"],
                    lo=result.get("lo"),
                    hi=result.get("hi"),
                )
            )
    write_csv(dest.with_suffix(".csv"), stats)
    if len(aligned) == 2000:
        target.mkdir(exist_ok=True, parents=True)
        write_csv(target / "gp_ard.csv", stats)
        centered = []
        for metric in all_fits["unit"][0]:
            keep = [
                (a[metric], b[metric])
                for a, b in zip(all_fits["unit"], all_fits["unit_standardized"], strict=True)
                if a[metric] is not None
            ]
            diff = [y - x for x, y in keep]
            result = bootstrap(diff, ("response_standardization", metric))
            centered.append(
                dict(
                    metric=metric,
                    n=len(keep),
                    unit_raw=float(np.mean([x for x, y in keep])),
                    unit_standardized=float(np.mean([y for x, y in keep])),
                    **result,
                    positive=sum(v > 0 for v in diff),
                    negative=sum(v < 0 for v in diff),
                    same=sum(v == 0 for v in diff),
                )
            )
        write_csv(target / "gp_ard_standardization.csv", centered)
    for r in stats:
        if r["metric"] in ("agreement", "nll_gap"):
            print(r["method"], r["metric"], r["n"], round(r["average"], 5))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    file = Path("results/sensitivity/gp_ard.jsonl")
    file.parent.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        recover(file)
        done = {r["key"] for r in parts(file)}
        todo = [i for i in range(args.limit) if str(i) not in done]
        t0 = time.monotonic()
        with file.open("a", buffering=1) as out:
            for j, i in enumerate(todo, 1):
                out.write(json.dumps(trial(i), separators=(",", ":"), allow_nan=False) + "\n")
                if j == 1 or j % 50 == 0 or j == len(todo):
                    elapsed = time.monotonic() - t0
                    print(
                        f"{j}/{len(todo)} in {elapsed:.1f}s, ETA {elapsed * (len(todo) - j) / (60 * j):.1f}min",
                        flush=True,
                    )
                if paused(file.parent) or paused(file.parent.parent):
                    raise SystemExit(75)
    summarize(file)


if __name__ == "__main__":
    main()
