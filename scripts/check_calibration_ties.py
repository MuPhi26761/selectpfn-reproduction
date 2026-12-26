"""Compare each bound with exhaustive binary labelings of small tied samples."""

import itertools
import json
from pathlib import Path

import numpy as np

from scripts.calibration_panel import tie_envelope


def check():
    tests = datasets = arrangements = 0
    maximum_error = 0.0
    for n in range(1, 9):
        for width in sorted({1, 2, 3, 5, n}):
            if width > n:
                continue
            indices = np.arange(n) // width
            scores = (indices + 1) / (indices.max() + 2)
            clusters = {}
            for labels in itertools.product([0, 1], repeat=n):
                totals = tuple(np.bincount(indices, weights=labels))
                clusters.setdefault(totals, []).append(labels)
            for members in clusters.values():
                datasets += 1
                actual = np.asarray(members, dtype=int)
                for bins in sorted({1, (n + 1) // 2, min(3, n), n}):
                    # Enumerate every ordering that preserves positive totals per tie.
                    rows = tie_envelope(scores, actual[-1], bins)
                    arrangements += len(actual)
                    for j, idx in enumerate(np.array_split(np.arange(n), bins)):
                        counts = actual[:, idx].sum(axis=1)
                        gaps = np.abs(counts / idx.size - scores[idx].mean())
                        gap = float(gaps.max())
                        row = rows[j]
                        assert (row["minimum"], row["maximum"]) == (counts.min(), counts.max())
                        assert row["random_exceedance"] == float((gaps > 0.05).mean())
                        maximum_error = max(maximum_error, abs(gap - row["max_gap"]))
                        tests += 1
    assert maximum_error < 1e-12
    return dict(
        examples=datasets,
        consistent_orderings=arrangements,
        bins_checked=tests,
        max_absolute_error=maximum_error,
    )


if __name__ == "__main__":
    result = check()
    path = Path("output/verification/intermediate_ties_check.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
