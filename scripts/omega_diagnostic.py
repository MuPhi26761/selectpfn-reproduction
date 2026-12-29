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
PAIRED_FILE = "omega_training_pairs.csv"
SWEEP_FILE = "omega_sweep_counts.csv"


def schedule_deltas(before, after, key, draws=2000):
    """Bootstrap whole datasets, retaining the two interaction positions as a pair."""
    if not before or len(before) != len(after):
        raise ValueError("Both schedules require the same nonempty grid")
    fields = ("key", "n", "snr", "rep", "active", "fingerprint", "method")
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in fields) or (a["step"], b["step"]) != (2000, 40000):
            raise ValueError("Different simulation, training seed or training duration")
    n = len(after)
    if len({r["key"] for r in after}) != n:
        raise ValueError("Repeated simulation")
    for metric, field, condition in [
        ("auprc", "auprc", None),
        ("det_800", "hit34", CONDITIONS[0]),
        ("det_1000", "hit34", CONDITIONS[1]),
    ]:
        groups = [
            np.asarray([r[field] for r in group if not condition or (r["n"], r["snr"]) == condition])
            for group in (before, after)
        ]
        x, y = groups
        if not len(x) or any(np.any((v < 0) | (v > 1)) for v in groups):
            raise ValueError("Missing or invalid sweep outcomes")
        yield dict(
            metric=metric,
            cases=len(x),
            initial=float(x.mean()),
            extended=float(y.mean()),
            **bootstrap(y - x, ("omega_duration", key, metric), draws),
        )


def pair_schedules(early, later, dest, draws=2000):
    """Identify both fits and the common 3,000-case test grid during CPU replay."""
    expected = [c.key for c in grid("sweep", 100)]
    pairs, coverage = [], []
    for late in sorted((later / "sweep").glob("omega-*.jsonl")):
        name = late.stem
        inputs = [early / "sweep" / late.name, late]
        data, signatures, hashes, devices = [], [], [], []
        for path, steps in zip(inputs, (2000, 40000), strict=True):
            meta = json.loads(path.with_suffix(".meta.json").read_bytes())
            config = meta["config"].copy()
            rows = list(parts(path))
            if (
                config.pop("steps") != steps
                or config["cells"] != 16000
                or config["name"] != name
                or meta["method"] != name
                or meta["step"] != steps
                or meta["full_schedule"]
                or [r["key"] for r in rows] != expected
                or any(r["model"] != meta["sha256"][:16] or r["method"] != name for r in rows)
            ):
                raise ValueError(f"Different test panel or training settings for {name}")
            data.append(rows)
            hashes.append(meta["sha256"])
            signatures.append((config, meta["device"], meta["precision"]))
            runs = dict.fromkeys((h["hardware"], h["precision"]) for h in meta.get("history", []))
            devices.append(" + ".join(f"{h} ({p})" for h, p in runs))
        if signatures[0] != signatures[1] or hashes[0] == hashes[1]:
            raise ValueError("Expected distinct networks, same evaluation and same model configuration")
        for row in schedule_deltas(*data, name, draws):
            if row["cases"] != (3000 if row["metric"] == "auprc" else 100):
                raise ValueError("Unexpected group size")
            pairs.append(
                dict(
                    model=name,
                    weights_2000=hashes[0],
                    weights_40000=hashes[1],
                    training_2000=devices[0],
                    training_40000=devices[1],
                    **row,
                )
            )
        coverage.append(dict(panel="omega_duration_" + name, cases=3000, planned=3000, complete=True))
    if not pairs:
        raise ValueError("The compact comparison has no verified measurements")
    write_csv(dest / PAIRED_FILE, pairs)
    return coverage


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


def paired_differences(stats, reference, cases=None):
    """Keep the two Table 6 detection conditions distinct from the pooled 30-cell mean."""
    for metric, values in stats.items():
        yield metric, values - reference[metric]
    if cases is None:
        return
    paired = stats["hit34"] - reference["hit34"]
    for n, snr in CONDITIONS:
        mask = np.array([(c.n, c.snr) == (n, snr) for c in cases])
        if mask.sum() != 100:
            raise ValueError("Expected 100 paired datasets in each reported interaction condition")
        yield f"det_{n}", paired[mask]


def evaluate(root, dest, panel="paper"):
    from scripts.standard_sweep import cells as sweep_cells

    folder = root / "sweep"
    cases = list(grid("sweep", repetitions("sweep", panel)))
    expected = [c.key for c in cases]
    by_name = {}
    profiles = set()
    meta = {}
    saved = []
    cells = []
    counts = []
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
        if any(
            (r["n"], r["snr"], r["rep"]) != (c.n, c.snr, c.rep) for r, c in zip(rows, cases, strict=True)
        ):
            raise ValueError("Recorded interaction conditions disagree with the common grid")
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
        if panel == "paper":
            counts.extend(
                dict(cell, sha256=obj["sha256"]) for cell in sweep_cells(rows, model=name, step=obj["step"])
            )
    if not by_name:
        return []
    for name, stats in by_name.items():
        saved.append(dict(**meta[name], **{k: float(v.mean()) for k, v in stats.items()}))
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "omega_diagnostic.csv", saved)
    if counts:
        write_csv(dest / SWEEP_FILE, counts)
    write_csv(dest / CELL_FILE, cells)
    if panel == "paper":
        from scripts.omega_curves import FILE, pooled

        write_csv(dest / FILE, pooled(by_name, meta))
    contrasts = []
    for name, stats in by_name.items():
        # A seed-zero fit at weight zero is the only corresponding zero-weight run.
        # Compare other seed-zero fits to that run, and compare the two seeds
        # of each positive weight to one another.
        match = "omega-00-0" if meta[name]["seed"] == 0 else name[:-1] + "0"
        if match == name or match not in by_name:
            continue
        compact = panel == "paper" and meta[name]["steps"] == 40000 and not meta[name]["full_schedule"]
        differences = paired_differences(stats, by_name[match], cases if compact else None)
        for metric, delta in differences:
            ci = bootstrap(delta, ("omega_comparison", metric))
            if compact:
                ci.update(
                    higher=int((delta > 0).sum()),
                    equal=int((delta == 0).sum()),
                    lower=int((delta < 0).sum()),
                )
            contrasts.append(dict(model=name, comparison=match, metric=metric, cases=len(delta), **ci))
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
