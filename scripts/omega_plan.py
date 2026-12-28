"""Count the Table 6 training tasks implied by each fixed batch target before fitting.

This is a deterministic replay of the dimensions. No networks, outcomes or data
values are generated. The schedule changes only the number of tasks per update.
"""

from __future__ import annotations

import csv
import hashlib
import math
from functools import lru_cache
from pathlib import Path

from scripts.omega_fit import ORDER, TARGET
from selectpfn.plan import profile_options
from selectpfn.prior import FAMILIES, Prior, batch_spec
from selectpfn.report import write_csv
from selectpfn.train import config


def matched(smaller, original, step):
    small, large = (batch_spec(step, cfg) for cfg in (smaller, original))
    if small[:3] != large[:3] or not 1 <= small[-1] <= large[-1]:
        raise ValueError("The dimensions must match and only the task count may decrease")
    return (*small, large[-1])


def design(model):
    a, b = (config(model, **profile_options(p, model)) for p in ("compact", "paper"))
    if (
        model not in ORDER
        or a["steps"] != TARGET
        or a["cells"] != 16000
        or b["cells"] != 350000
        or dict(a, cells=b["cells"]) != b
    ):
        raise ValueError("Unexpected Table 6 training schedule")
    return a, b


@lru_cache(maxsize=len(ORDER))
def volumes(model):
    compact, paper = design(model)
    seed = compact["seed"]
    phases = []
    stream = hashlib.sha256()
    for phase, limit in enumerate((50, 200, 500)):
        start = (TARGET * phase + 2) // 3
        stop = (TARGET * (phase + 1) + 2) // 3
        tasks = cells = paper_tasks = paper_cells = one = over = equal = high = 0
        for step in range(start, stop):
            total, n, p, bs, reference = matched(compact, paper, step)
            if p > limit:
                raise ValueError("Different feature curriculum")
            size = total * p
            tasks += bs
            cells += size * bs
            paper_tasks += reference
            paper_cells += size * reference
            high = max(high, size)
            over += size > compact["cells"]
            one += bs == 1
            equal += bs == reference
            stream.update(f"{step},{total},{n},{p},{bs},{reference}\n".encode("ascii"))
        phases.append(
            dict(
                seed=seed,
                first=start + 1,
                last=stop,
                updates=stop - start,
                max_p=limit,
                tasks=tasks,
                cells=cells,
                paper_tasks=paper_tasks,
                paper_cells=paper_cells,
                single_task_updates=one,
                oversized_tasks=over,
                identical_batches=equal,
                largest_task=high,
                cumulative_shape_sha256=stream.hexdigest(),
            )
        )
    return tuple(phases)


def counts(model):
    compact, _ = design(model)
    phases = volumes(model)
    priors = Prior(**compact["prior"]).weights()
    if (
        FAMILIES[-1] != "interact"
        or not math.isclose(sum(priors), 1.0)
        or not math.isclose(priors[-1], compact["prior"]["omega"])
    ):
        raise ValueError("Different interaction component")
    totals = {
        k: sum(r[k] for r in phases)
        for k in (
            "updates",
            "tasks",
            "cells",
            "paper_tasks",
            "paper_cells",
            "single_task_updates",
            "oversized_tasks",
            "identical_batches",
        )
    }
    return dict(
        order=ORDER.index(model) + 1,
        model=model,
        seed=compact["seed"],
        target_cells=compact["cells"],
        **totals,
        cell_fraction=totals["cells"] / totals["paper_cells"],
        task_fraction=totals["tasks"] / totals["paper_tasks"],
        shape_sha256=phases[-1]["cumulative_shape_sha256"],
        **{f"weight_{k}": float(p) for k, p in zip(FAMILIES, priors, strict=True)},
    )


def build(training=Path("output/budget/training.csv"), dest=Path("output/verification")):
    with training.open(newline="") as source:
        full = {row["model"]: row for row in csv.DictReader(source) if row["profile"] == "paper"}
    rows = [counts(model) for model in ORDER]
    for r in rows:
        prior = full[r["model"]]
        if any(
            int(prior[k]) != r[j]
            for k, j in (("updates", "updates"), ("tasks", "paper_tasks"), ("cells", "paper_cells"))
        ):
            raise ValueError("The original simulation plan has changed")
    for seed in range(2):
        subset = [r for r in rows if r["seed"] == seed]
        if len({r["shape_sha256"] for r in subset}) != 1:
            raise ValueError("Non-comparable input sizes")
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "omega_plan.csv", rows)
    write_csv(dest / "omega_phases.csv", [dict(model=m, **r) for m in ORDER for r in volumes(m)])
    return rows


if __name__ == "__main__":
    for row in build():
        print(row["model"], row["tasks"], row["cells"], row["cell_fraction"])
