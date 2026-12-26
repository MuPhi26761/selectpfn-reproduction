"""Replay rare conditional-label failures and test the optional relabelling rule."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta

from selectpfn.bench import parts
from selectpfn.prior import Prior, task_at


def replay(i):
    k = 0
    while True:
        t = task_at(i, base=k, study="label-audit", audit=True)
        if t.family != "gp":
            break
        k += 1
    fixed = task_at(i, base=k, study="label-audit", audit=True, prior=Prior(relabel=True))
    removed = np.flatnonzero(t.mask & ~fixed.mask).tolist()
    assert removed == t.info["leftover_columns"]
    assert t.info["intervention_max"] < 1e-8
    assert np.array_equal(t.x, fixed.x)
    return dict(
        case=i,
        retry=k,
        design=t.family,
        total=len(t.x),
        context=t.n,
        p=len(t.mask),
        original=np.flatnonzero(t.mask).tolist(),
        frozen=t.info["frozen_columns"],
        removed=removed,
        corrected=np.flatnonzero(fixed.mask).tolist(),
        max_function_change=t.info["intervention_max"],
        noise_uses_removed=t.info.get("noise_input") in removed,
        noise=t.info["noise"],
        same_response=bool(np.array_equal(t.y, fixed.y)),
    )


def main():
    all_rows = list(parts(Path("results/numerics/audit.jsonl")))
    assert sorted(int(r["key"]) for r in all_rows) == list(range(114000))
    records = [replay(int(r["key"])) for r in all_rows if r["violations"]]
    n = len(all_rows)
    k = len(records)
    result = dict(
        tasks=n,
        frozen_tasks=sum(r["frozen"] > 0 for r in all_rows),
        affected=k,
        probability=k / n,
        upper_one_sided_95=float(beta.ppf(0.95, k + 1, n - k)),
        by_family=dict(Counter(r["design"] for r in records)),
        replayed=records,
    )
    output = Path("output/verification")
    output.mkdir(exist_ok=True, parents=True)
    (output / "relabel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(k, "replayed events", result["by_family"], "upper limit", result["upper_one_sided_95"])
    for r in records:
        print(r["case"], r["removed"], r["max_function_change"], r["same_response"])


if __name__ == "__main__":
    main()
