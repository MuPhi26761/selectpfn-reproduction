"""Exact AP limits and mean over tie orderings. Analysis only. Never change the primary estimate."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path


def tie_effect(q, active):
    active = set(active)
    if not 0 < len(active) < len(q):
        raise ValueError("Both classes are required")
    total = Counter(q)
    pos = Counter(q[j] for j in active)
    best = worst = uniform = grouped = 0.0
    earlier = hits = 0
    for v in sorted(total, reverse=True):
        m, k = total[v], pos[v]
        grouped += k * (hits + k) / (earlier + m)
        for i in range(1, k + 1):
            best += (hits + i) / (earlier + i)
            worst += (hits + i) / (earlier + m - k + i)
        # Given a positive at rank i within a tie, the preceding i-1
        # positions have a hypergeometric distribution.
        for i in range(1, m + 1):
            previous = (k - 1) * (i - 1) / max(1, m - 1)
            uniform += k / m * (hits + 1 + previous) / (earlier + i)
        earlier += m
        hits += k
    assert worst - 1e-12 <= uniform <= best + 1e-12
    return dict(
        p=len(q),
        unique=len(total),
        tied=sum(m for m in total.values() if m > 1),
        ap=grouped / hits,
        best=best / hits,
        worst=worst / hits,
        random_order=uniform / hits,
    )


def summarize(r):
    row = tie_effect(r["q"], r["active"])
    if abs(row["ap"] - r["auprc"]) > 1e-10:
        raise ValueError(f"Different AP at {r['key']}")
    return dict(key=r["key"], step=r["step"], **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/verification/ties.csv"))
    a = parser.parse_args()
    rows = []
    with zipfile.ZipFile("output/colab/SelectPFN-check-results.zip") as z:
        for study in ("low", "main"):
            f = f"results/{study}/main-0.jsonl"
            for backend, source in (
                ("cuda-bf16", z.read("check/" + f)),
                ("cpu-fp32", (Path("output/colab/CPU-check") / f).read_bytes()),
            ):
                for raw in source.splitlines():
                    rows.append(dict(profile="check", backend=backend, **summarize(json.loads(raw))))
    for root, profile in (("pilot", "compact"), ("pilot/paper", "paper")):
        for f in sorted(Path(root).glob("step-*/low/main-0.jsonl")):
            for raw in f.read_bytes().splitlines():
                rows.append(dict(profile=profile, backend="cpu-fp32", **summarize(json.loads(raw))))
    with a.out.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Score vectors", len(rows))


if __name__ == "__main__":
    main()
