"""Validate independent BART/DART reruns against the original selection-only records.

Compare the full JSON object except elapsed time, including case identifiers,
data fingerprints, model seeds, rankings and selected variables. Ignore an
unfinished trailing line. No fitted parameter is chosen by this comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from selectpfn.report import write_csv

LIMITS = {"main": 951, "low": 2400, "known": 1400}


def rows(path, limit):
    if not path.is_file():
        return []
    output = []
    seen = set()
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            obj = json.loads(line)
            if obj.pop("seconds") < 0 or obj["key"] in seen:
                raise ValueError(path)
            seen.add(obj["key"])
            output.append(obj)
            if len(output) == limit:
                break
    return output


def verify(original, corrected, count):
    a, b = rows(original, count), rows(corrected, count)
    if len(a) != count or len(b) > len(a):
        raise ValueError(f"Expected {count} original rows in {original}")
    matched = 0
    digest = hashlib.sha256()
    for x, y in zip(a, b):
        if x != y:
            diffs = [k for k in x.keys() | y.keys() if x.get(k) != y.get(k)]
            raise ValueError(f"{corrected}, {x['key']} differs in {diffs}")
        digest.update(json.dumps(y, sort_keys=True, allow_nan=False).encode() + b"\n")
        matched += 1
    return dict(
        planned=count,
        repeated=len(b),
        identical=matched,
        completed=matched == count,
        content_sha256=digest.hexdigest() if matched else "",
    )


def compare(before, after, out):
    report = []
    for study, count in LIMITS.items():
        for method in ("bart", "dart"):
            key = Path(study) / f"{method}.jsonl"
            evidence = verify(before / key, after / key, count)
            report.append(dict(study=study, method=method, **evidence))
    out.parent.mkdir(exist_ok=True, parents=True)
    write_csv(out, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, default=Path("results"))
    p.add_argument("--after", type=Path, default=Path("runs/tree-replay/results"))
    p.add_argument("--output", type=Path, default=Path("output/verification/tree_replay.csv"))
    args = p.parse_args()
    rows_out = compare(args.before, args.after, args.output)
    print(
        "Identical except elapsed time",
        sum(r["identical"] for r in rows_out),
        "out of",
        sum(r["planned"] for r in rows_out),
        "planned fits",
    )
