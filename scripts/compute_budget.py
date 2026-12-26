"""Replay the dimension stream without drawing any responses or training models."""

from pathlib import Path

import numpy as np

from selectpfn.prior import batch_spec
from selectpfn.report import dump, write_csv
from selectpfn.train import REGISTRY, config


def profile(cfg):
    dual = 2 if cfg["prior"]["kind"] == "knockoff" else 1
    nsteps = cfg["steps"]
    stream = np.array([batch_spec(i, cfg) for i in range(nsteps)], dtype=np.int64)
    total, n, p, _ = stream.T
    p = p * dual
    one = total * p
    example = np.argmax(one)
    description = dict(
        steps=nsteps,
        widest=int(p.max()),
        largest_table=int(one.max()),
        largest_step=int(example + 1),
        largest_context=int((n * p).max()),
    )
    phases = []
    for j in range(3):
        which = (3 * np.arange(nsteps) // nsteps) == j
        sub = one[which]
        phases.append(
            dict(
                phase=j + 1,
                rows_mean=float(np.mean(total[which])),
                features_mean=float(np.mean(p[which])),
                steps=len(sub),
                max_table=int(sub.max()),
                median_table=float(np.median(sub)),
                n_gt_48000=int((sub > 48000).sum()),
                n_gt_120000=int((sub > 120000).sum()),
                n_gt_280000=int((sub > 280000).sum()),
            )
        )
    for tag, budget in (("paper", 350000), ("compact", 16000)):
        size = np.maximum(np.rint(budget / one).astype(np.int64), 1)
        if cfg["cells"] == budget:
            assert np.array_equal(size, stream[:, 3])
        description[tag + "_tasks"] = int(size.sum())
        description[tag + "_cells"] = int((size * one).sum())
        description[tag + "_context_cells"] = int((size * n * p).sum())
        description[tag + "_max_batch"] = int(size.max())
    return description, phases


def main():
    seen = {}
    results = []
    by_phase = []
    for name in REGISTRY:
        cfg = config(name)
        key = (
            cfg["seed"],
            cfg["steps"],
            cfg["prior"]["kind"] in ("gp", "knockoff") and cfg["prior"]["kind"],
        )
        if key not in seen:
            seen[key] = profile(cfg)
        basic, phases = seen[key]
        results.append(dict(model=name, **basic))
        by_phase.extend(dict(model=name, **p) for p in phases)
        print(
            name,
            basic["steps"],
            basic["paper_tasks"],
            basic["compact_tasks"],
            basic["largest_table"],
            flush=True,
        )
    dst = Path("output/verification")
    dst.mkdir(parents=True, exist_ok=True)
    write_csv(dst / "budget.csv", results)
    write_csv(dst / "budget_phases.csv", by_phase)
    total = {
        k: sum(r[k] for r in results)
        for k in ("steps", "paper_cells", "paper_tasks", "compact_cells", "compact_tasks")
    }
    dump(dst / "budget.json", total)
    print(total)


if __name__ == "__main__":
    main()
