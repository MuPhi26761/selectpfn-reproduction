"""Record the ex ante panels and absolute simulation counts for each resource tier."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from functools import lru_cache

from selectpfn.budget import PANELS, PLAN, record_count, repetitions
from selectpfn.evaluate import recommended, rows_to_run
from selectpfn.plan import profile_options
from selectpfn.prior import batch_spec
from selectpfn.train import REGISTRY, config, milestones

OUT = Path("output/budget")


def save(dest, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keys(study, panel):
    for item in rows_to_run(study, repetitions(study, panel), 0, 1, set()):
        if isinstance(item, int):
            yield str(item)
        elif isinstance(item, tuple):
            yield item[0].key + "/" + item[1]
        else:
            yield item.key


@lru_cache(maxsize=56)
def panel_info(study, panel):
    labels = list(keys(study, panel))
    if len(set(labels)) != len(labels) or len(labels) != record_count(study, panel):
        raise ValueError((study, panel))
    return dict(
        study=study,
        panel=panel,
        settings=PLAN[study][0],
        repetitions=repetitions(study, panel),
        rows=len(labels),
        ordered_keys_sha256=hashlib.sha256(("\n".join(labels) + "\n").encode()).hexdigest(),
    )


def panels():
    return [panel_info(study, panel) for study in PLAN for panel in PANELS]


def schedule(profile):
    for name in REGISTRY:
        cfg = config(name, **profile_options(profile, name))
        for pos in milestones(cfg):
            method = name if name != "gp" else "gp-25k" if pos == cfg["steps"] // 4 else "gp-100k"
            for study in recommended(name):
                yield dict(
                    model=name,
                    method=method,
                    step=pos,
                    study=study,
                    draws=64 if study in ("gp", "response", "prediction", "support_predict") else "",
                    **{p: record_count(study, p) for p in PANELS},
                )


def simulation(cfg):
    doubled = 2 if cfg["prior"]["kind"] == "knockoff" else 1
    cells = tasks = high = 0
    for i in range(cfg["steps"]):
        rows, _, p, batch = batch_spec(i, cfg)
        one = rows * p * doubled
        tasks += batch
        cells += batch * one
        high = max(high, one)
    return tasks, cells, high


def models():
    ref = {r["model"]: r for r in csv.DictReader(Path("output/verification/budget.csv").open())}
    result = []
    for name in REGISTRY:
        for profile in ("paper", "budget", "short"):
            cfg = config(name, **profile_options(profile, name))
            if profile == "paper":
                a = ref[name]
                tasks, cells, high = map(int, (a["paper_tasks"], a["paper_cells"], a["largest_table"]))
            else:
                tasks, cells, high = simulation(cfg)
            model = cfg["model"]
            result.append(
                dict(
                    model=name,
                    profile=profile,
                    seed=cfg["seed"],
                    prior=cfg["prior"]["kind"],
                    width=model["width"],
                    layers=model["layers"],
                    heads=model["heads"],
                    max_rows=cfg["max_rows"],
                    max_p=cfg["max_p"],
                    target_cells=cfg["cells"],
                    updates=cfg["steps"],
                    milestones=" ".join(map(str, milestones(cfg))),
                    tasks=tasks,
                    cells=cells,
                    largest_single_task=high,
                    cell_fraction=cells / int(ref[name]["paper_cells"]),
                )
            )
    return result


def build():
    save(OUT / "panels.csv", panels())
    jobs = list(schedule("budget"))
    save(OUT / "jobs.csv", jobs)
    for p in PANELS:
        print("Panel", p, sum(x[p] for x in jobs), flush=True)
    table = models()
    save(OUT / "training.csv", table)
    plans = {}
    for p in ("paper", "budget", "short"):
        subset = [x for x in table if x["profile"] == p]
        plans[p] = {k: sum(x[k] for x in subset) for k in ("updates", "tasks", "cells")}
        print(p, plans[p], flush=True)
    summary = {
        "profiles": plans,
        "evaluation_jobs": len(jobs),
        "cases": {p: sum(x[p] for x in jobs) for p in PANELS},
        "counting": "Model evaluation records, with repeated settings across models. Controls are separate. Predictions use 64 subset draws.",
        "cells": "A single task can exceed its target. Totals use the exact step-indexed shape stream, with both knockoff columns.",
    }
    (OUT / "design.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    build()
