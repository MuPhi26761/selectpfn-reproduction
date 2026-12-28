"""Separate changes in ranking and threshold decisions in the prior-weight sweep.

This secondary analysis reuses the complete requested query grid. It never substitutes a
different decision threshold for that in the paper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.budget import repetitions
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

CELL_FILE = "omega_conditions.csv"
CONDITIONS = ((800, 5), (1000, 20))


def interaction_cells(rows, expected):
    """Resolve the two pure-interaction variables after the column permutation."""
    for n, snr in CONDITIONS:
        group = [r for r in rows if (r["n"], r["snr"]) == (n, snr)]
        if len(group) != expected or {r["rep"] for r in group} != set(range(expected)):
            raise ValueError(f"Unbalanced interaction cell at {n}, {snr}")
        values = []
        for r in group:
            pair = r["active"][2:4]
            if len(set(pair)) != 2 or not all(0 <= j < len(r["q"]) for j in pair):
                raise ValueError("Invalid pair of interaction indices")
            probs = [r["q"][j] for j in pair]
            if not all(0 <= value <= 1 for value in probs):
                raise ValueError("Invalid interaction probabilities")
            selected = {j for j in pair if r["q"][j] > 0.5}
            if selected != set(pair).intersection(r["indices"]) or len(selected) != 2 * r["hit34"]:
                raise ValueError("Interaction probability and selection disagree")
            values.append(probs)
        q = np.asarray(values, dtype=float)
        hits = (q > 0.5).sum(axis=1)
        yield dict(
            n=n,
            snr=snr,
            cases=expected,
            slots=2 * expected,
            hits=int(hits.sum()),
            none=int((hits == 0).sum()),
            one=int((hits == 1).sum()),
            both=int((hits == 2).sum()),
            detection=float(hits.mean() / 2),
            mean_probability=float(q.mean()),
            max_probability=float(q.max()),
        )


def measures(rows):
    q = np.array([r["q"] for r in rows], float)
    active = np.array([r["active"] for r in rows], int)
    if (
        q.shape != (len(rows), 50)
        or active.shape != (len(rows), 6)
        or not np.isfinite(q).all()
        or np.min(q) < 0
        or np.max(q) > 1
    ):
        raise ValueError("Invalid inclusion probabilities or active set")
    truth = np.zeros_like(q, bool)
    np.put_along_axis(truth, active, True, axis=1)
    if not (truth.sum(1) == 6).all():
        raise ValueError("Expected six distinct active predictors")
    prob = np.take_along_axis(q, active, axis=1)
    null = q[~truth].reshape(len(rows), 44)
    pair = prob[:, 2:4]
    diff = pair[:, :, None] - null[:, None, :]
    stats = dict(
        auprc=np.array([r["auprc"] for r in rows]),
        hit34=(pair > 0.5).mean(1),
        selected=(q > 0.5).sum(1),
        pair_pip=pair.mean(1),
        null_pip=null.mean(1),
        pair_advantage=diff.mean((1, 2)),
        pair_auc=((diff > 0) + 0.5 * (diff == 0)).mean((1, 2)),
        pair_ties=(diff == 0).mean((1, 2)),
        strong_pip=prob[:, 5],
        maximum=q.max(1),
    )
    for k in ("hit34", "selected"):
        np.testing.assert_array_equal(stats[k], [r[k] for r in rows])
    return stats


def evaluate(root, dest, panel="paper"):
    folder = root / "sweep"
    expected = [c.key for c in grid("sweep", repetitions("sweep", panel))]
    by_name = {}
    profiles = set()
    meta = {}
    saved = []
    cells = []
    lower = None
    for src in sorted(folder.glob("omega-*.jsonl")):
        name = src.stem
        obj = json.loads(src.with_suffix(".meta.json").read_text())
        rows = list(parts(src))
        if len(rows) < len(expected):
            continue
        if (
            [r["key"] for r in rows] != expected
            or name != obj["method"]
            or not all(r["model"] == obj["sha256"][:16] and r["step"] == obj["step"] for r in rows)
        ):
            raise ValueError(f"Different or unpaired sweep records for {name}")
        cfg = obj["config"].copy()
        if cfg.pop("name") != name or cfg["steps"] != obj["step"]:
            raise ValueError("Only completed schedules are eligible for this comparison")
        prior = cfg.pop("prior")
        if prior["kind"] != "sweep" or prior["relabel"]:
            raise ValueError("Unexpected prior")
        weight = prior["omega"]
        s = cfg.pop("seed")
        if name != f"omega-{int(round(weight * 100)):02d}-{s}":
            raise ValueError("Unexpected weight or training seed")
        profiles.add(
            (json.dumps(cfg, sort_keys=True), obj["full_schedule"], obj["device"], obj["precision"])
        )
        if len(profiles) != 1:
            raise ValueError("Keep training schedules and evaluation environments separate")
        key_data = [(r["fingerprint"], r["active"]) for r in rows]
        if lower is not None and key_data != lower:
            raise ValueError("Compared methods used different datasets")
        lower = key_data
        by_name[name] = measures(rows)
        meta[name] = dict(
            model=name,
            seed=s,
            omega=weight,
            full_schedule=obj["full_schedule"],
            steps=obj["step"],
            tasks=obj["tasks"],
            cells=obj["cells"],
            cases=len(rows),
            model_sha256=obj["sha256"],
        )
        for cell in interaction_cells(rows, repetitions("sweep", panel)):
            cells.append({**meta[name], **cell})
    if not by_name:
        return []
    for name, stats in by_name.items():
        saved.append(dict(**meta[name], **{k: float(v.mean()) for k, v in stats.items()}))
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "omega_diagnostic.csv", saved)
    write_csv(dest / CELL_FILE, cells)
    contrasts = []
    for name, stats in by_name.items():
        # A seed-zero fit at weight zero is the only corresponding zero-weight run.
        # Compare other seed-zero fits to that run, and compare the two seeds
        # of each positive weight to one another.
        match = "omega-00-0" if meta[name]["seed"] == 0 else name[:-1] + "0"
        if match == name or match not in by_name:
            continue
        for metric, vals in stats.items():
            delta = vals - by_name[match][metric]
            ci = bootstrap(delta, ("omega_comparison", metric))
            contrasts.append(dict(model=name, comparison=match, metric=metric, cases=len(vals), **ci))
    if contrasts:
        write_csv(dest / "omega_contrasts.csv", contrasts)
    return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    for result in evaluate(a.root, a.dest):
        print(result)
