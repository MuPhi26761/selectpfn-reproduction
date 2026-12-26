"""Regenerate the public task draws for the A100 probe without using a model."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from scripts.a100_benchmark import PHASE2, PHASE3, SPLIT, STRESS, UNSPLIT, prepare
from selectpfn import train
from selectpfn.prior import batch_spec


def partitions():
    """Count microbatch splits from dimensions only, before any A100 trials."""
    cfg = train.config("main-0")
    groups = dict(
        timed=PHASE2 + PHASE3,
        stress=STRESS,
        validation=range(48067, 48144),
        second=range(48067, 53334),
        third=range(53334, 80000),
    )
    counts = {}
    for key, steps in groups.items():
        shapes = [batch_spec(i, cfg) for i in steps]
        row = {
            "size": len(steps),
            "tasks": sum(b for r, n, p, b in shapes),
            "cells": sum(b * r * p for r, n, p, b in shapes),
        }
        for limit in (SPLIT, UNSPLIT):
            row[str(limit)] = sum(b > 1 and r * p * b > limit for r, n, p, b in shapes)
        counts[key] = row
    return counts


def create():
    cfg = train.config("main-0")
    answer = {}
    for index in PHASE2 + PHASE3 + STRESS:
        case = prepare(index, cfg, train.task_batch(index, cfg))
        _, x, y, labels, n, samplers, sha = case
        answer[str(index + 1)] = dict(
            sha256=sha,
            dimensions=list(x.shape),
            context=n,
            cells=int(x.size),
            positives=int(labels.sum()),
            forced=int(samplers[0].sum()),
            sampled=int(samplers[1].sum()),
        )
    return dict(numpy=np.__version__, scipy=scipy.__version__, inputs=answer)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("output/verification/a100-local-inputs.json"))
    p.add_argument("--coverage", type=Path)
    args = p.parse_args()
    result = create()
    if args.out.exists() and json.loads(args.out.read_text()) != result:
        raise ValueError("Existing batch fingerprints differ")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.coverage:
        counts = partitions()
        if args.coverage.is_file() and json.loads(args.coverage.read_text()) != counts:
            raise ValueError("Refusing to replace a different schedule")
        args.coverage.write_text(json.dumps(counts, indent=2) + "\n")
    print(
        len(result["inputs"]),
        "paired inputs,",
        sum(r["dimensions"][0] for r in result["inputs"].values()),
        "training tasks",
        sum(r["cells"] for r in result["inputs"].values()),
        "cells",
    )
