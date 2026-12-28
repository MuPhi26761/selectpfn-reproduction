"""Reproduce the breakdown of the partial Table 9 check from its 144 ratios."""

import math
from itertools import product
from pathlib import Path

import numpy as np

from scripts.release_status import read
from selectpfn.report import write_csv

GRID = {
    "design": list("ABCD"),
    "n": ["100", "300"],
    "p": ["50", "200", "500"],
    "rho": ["0.0", "0.5", "0.8"],
    "snr": ["1", "5"],
}


def groups(summary, settings):
    """Each factor independently partitions the same 144 configurations."""
    reps = int(summary["replicates"])
    expected = set(product(*GRID.values()))
    if (
        len(settings) != 144
        or {tuple(row[k] for k in GRID) for row in settings} != expected
        or int(summary["cases"]) != 144 * reps
        or any(row[k] != summary[k] for row in settings for k in ("model", "sha256", "step", "replicates"))
        or any(int(r["cases"]) != reps or not 0 < float(r["bma_tab"]) < math.inf for r in settings)
    ):
        raise ValueError("Check all 144 prediction settings, weights and counts")
    for dim, labels in {"all": ["all"], **GRID}.items():
        for label in labels:
            x = np.asarray([float(r["bma_tab"]) for r in settings if dim == "all" or r[dim] == label])
            ratio = math.exp(np.mean(np.log(x)))
            above = int((x > 1.05).sum())
            if dim == "all" and (
                not math.isclose(ratio, float(summary["bma_tab"]), rel_tol=0, abs_tol=1e-14)
                or above != int(summary["exceed"])
                or float(max(x)) != float(summary["worst"])
            ):
                raise ValueError("The published group breakdown must recover the paired aggregate")
            yield dict(
                step=summary["step"],
                repeats=reps,
                dimension=dim,
                level=label,
                settings=len(x),
                cases=len(x) * reps,
                lower=int((x < 1).sum()),
                equal=int((x == 1).sum()),
                above_105=above,
                ratio=ratio,
                worst=float(max(x)),
            )


def run(folder):
    totals = read(folder / "table9_estimates.csv")
    cells = read(folder / "table9_settings.csv")
    labels = [(r["step"], r["replicates"]) for r in totals]
    if len(labels) != len(set(labels)) or len(cells) != len(labels) * 144 or not labels:
        raise ValueError("Expected distinct standard model checkpoints and panel sizes")
    result = []
    for key, summary in zip(labels, totals, strict=True):
        if summary["model"] != "main-0":
            raise ValueError("Expected the standard network with seed zero")
        subset = [r for r in cells if (r["step"], r["replicates"]) == key]
        result.extend(groups(summary, subset))
    write_csv(folder / "groups.csv", result)


if __name__ == "__main__":
    run(Path("output/verification/prediction-720"))
