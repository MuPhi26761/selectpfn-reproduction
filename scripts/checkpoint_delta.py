"""Paired, secondary comparison of the last two checkpoints saved on December 26.

Keep this diagnostic independent of the scheduled learning curve. Both models
are interim states. Differences are later minus earlier on the same datasets,
with resampling conditional on the two fitted models.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.budget_panel import eligible, selected
from scripts.check_runs import audit
from scripts.checkpoint_grid import MEASURES, vectorize
from scripts.learning_curve import MODEL, cfg_at, verify_checkpoint, verify_inference
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap

BEFORE = 48067
AFTER = 51039
INPUTS = {
    BEFORE: Path(f"runs/trajectory/step-{BEFORE}/main-grid"),
    AFTER: Path(f"runs/diagnostics/step-{AFTER}"),
}
OUT = Path(f"output/verification/interim-{AFTER}")


def validated_panel(root, step):
    keys = eligible("main", "paper", MODEL)
    meta, data = selected(root, "main", MODEL, keys, strict=True)
    if not meta or len(data) != len(keys):
        raise ValueError(f"Complete both 7,200-case grids first. {step} has {len(data)} rows.")
    cfg = cfg_at(BEFORE)
    identity = verify_checkpoint(step, cfg)
    verify_inference(meta, step, "main", identity, cfg)
    for raw in data.values():
        row = json.loads(raw)
        if row["step"] != step or row["model"] != identity["weights"][:16]:
            raise ValueError(f"Mixed checkpoints at {step}")
    return data, dict(model=identity, observations=audit(root, verify_rounding=True))


def paired(before, after, draws=2000):
    reference = {k: json.loads(raw) for k, raw in before.items()}
    a = vectorize(before, reference, MODEL)
    b = vectorize(after, reference, MODEL)
    designs = np.array([r["design"] for r in reference.values()])
    if set(designs) != set("ABCD") or len(set(np.unique(designs, return_counts=True)[1])) != 1:
        raise ValueError("Expected equal numbers of cases from all four designs")
    rows = []
    for group in ("all", *"ABCD"):
        idx = np.ones(len(designs), dtype=bool) if group == "all" else designs == group
        for metric in MEASURES:
            x, y = a[metric][idx], b[metric][idx]
            key = f"interim-{BEFORE}-{AFTER}-{group}-{metric}"
            rows.append(
                dict(
                    design=group,
                    metric=metric,
                    primary=group == "all" and metric == "auprc",
                    cases=len(x),
                    **{f"step_{BEFORE}": float(x.mean()), f"step_{AFTER}": float(y.mean())},
                    **bootstrap(y - x, key, draws=draws),
                )
            )
    return rows


def main():
    before, first = validated_panel(INPUTS[BEFORE], BEFORE)
    after, last = validated_panel(INPUTS[AFTER], AFTER)
    rows = paired(before, after)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "paired.csv", rows)
    dump(
        OUT / "audit.json",
        dict(
            first=first,
            last=last,
            matched_datasets=len(before),
            comparison="later minus earlier, conditional on these two interim states",
            draws=2000,
            interval=0.95,
            part_of_learning_curve=False,
        ),
    )
    print(next(r for r in rows if r["primary"]))


if __name__ == "__main__":
    main()
