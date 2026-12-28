"""Reconstruct Table 10 from signed statistics, including the small-support constraint."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

MODEL_COUNTS = "knockoff_selection_counts.csv"


def threshold(w, level):
    # Test the admissibility condition at every distinct absolute score. Negative
    # thresholds and zero are excluded. Both signs of tied values enter together.
    values = defaultdict(lambda: [0, 0])
    for j, x in enumerate(w):
        if not math.isfinite(x):
            raise ValueError(f"Nonfinite statistic at {j}")
        if x:
            values[abs(x)][int(x < 0)] += 1
    pos = sum(a for a, b in values.values())
    neg = sum(b for a, b in values.values())
    for t, (a, b) in sorted(values.items()):
        if (1 + neg) * 100 <= level * max(1, pos):
            return t, neg
        pos -= a
        neg -= b
    return math.inf, 0


def inspect(r, level):
    w = r["w"]
    true = set(r["active"])
    cutoff, neg = threshold(w, level)
    found = {j for j, x in enumerate(w) if x >= cutoff}
    hits = found & true
    n = len(found)
    fdp = (n - len(hits)) / max(1, n)
    power = len(hits) / len(true)
    if n and n < math.ceil(100 * (1 + neg) / level):
        raise AssertionError("Too few discoveries for a valid knockoff+ decision")
    if abs(r[f"fdr_{level}"] - fdp) > 1e-12 or abs(r[f"power_{level}"] - power) > 1e-12:
        raise ValueError(f"Inconsistent raw statistics at {r['key']}")
    return dict(
        key=r["key"],
        active=len(true),
        threshold=cutoff if n else None,
        selected=n,
        true_discoveries=len(hits),
        false_discoveries=n - len(hits),
        negative_tail=neg,
        fdp=fdp,
        power=power,
    )


def summarize(files):
    data = defaultdict(list)
    cases = {}
    for path in files:
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                r = json.loads(line)
                name = r["method"]
                tag = (name, r["key"])
                if tag in cases:
                    raise ValueError(f"Repeated case {tag}")
                cases[tag] = r["fingerprint"]
                if r["group"] == "small" and len(r["active"]) > 8:
                    raise AssertionError("Bad support-size group")
                if r["group"] == "big" and len(r["active"]) != 20:
                    raise AssertionError("Bad support-size group")
                for level in (10, 20):
                    data[name, r["group"], r["type"], level].append(inspect(r, level))
    out = []
    examples = []
    for (name, group, construction, level), a in sorted(data.items()):
        n = len(a)
        positive = [r for r in a if r["selected"]]
        fdp = [r["fdp"] for r in a]
        fdr = mean(fdp)
        power = mean(r["power"] for r in a)
        minimum = math.ceil(100 / level)
        fdp_lower = max(0, 1 - max(r["active"] for r in a) / minimum)
        prob = len(positive) / n
        if not (power <= prob + 1e-12 and fdp_lower * prob <= fdr + 1e-12):
            raise AssertionError("Empirical bound failed")
        if positive and level == 10 and group == "small":
            witness = min(positive, key=lambda r: (r["selected"], r["key"]))
            if witness["false_discoveries"] < 2:
                raise AssertionError("No such admissible threshold for at most eight active variables")
            examples.append(dict(method=name, construction=construction, **witness))
        out.append(
            dict(
                method=name,
                group=group,
                construction=construction,
                nominal=level / 100,
                n=n,
                expected=3200 if group == "small" else 1600,
                nonempty=len(positive),
                fraction_nonempty=prob,
                selected_minimum_required=minimum,
                min_positive_discoveries=min((r["selected"] for r in positive), default=None),
                min_false_discoveries=min((r["false_discoveries"] for r in positive), default=None),
                minimum_fdp_conditional=fdp_lower,
                mean_fdp_conditional=mean(r["fdp"] for r in positive) if positive else None,
                fdr=fdr,
                se=stdev(fdp) / math.sqrt(n) if n > 1 else None,
                power=power,
                empirical_power_ceiling=min(1.0, fdr / fdp_lower) if fdp_lower else 1.0,
            )
        )
    return out, examples


def model_counts(root, dest, panel):
    """Reconstruct both rules on identical simulated datasets for the learned model."""
    from scripts.budget_panel import eligible, selected
    from selectpfn.data import SIZES
    from selectpfn.report import write_csv

    ids = eligible("knockoff", panel, "knockoff")
    meta, data = selected(root, "knockoff", "knockoff", ids, strict=True)
    if len(data) != len(ids):
        return False
    by_case = {}
    for key, raw in data.items():
        row = json.loads(raw)
        name, kind = key.rsplit("/", 1)
        if (
            row["type"] != kind
            or kind not in ("exact", "second")
            or row["method"] != "knockoff"
            or row["step"] != meta["step"]
            or row["model"] != meta["sha256"][:16]
            or not row["fingerprint"]
            or len(row["w"]) != row["p"]
            or row["design"] != name.split("/")[1]
            or len(set(row["active"])) != SIZES[row["design"]]
            or len(row["active"]) != SIZES[row["design"]]
            or not all(0 <= j < row["p"] for j in row["active"])
        ):
            raise ValueError(f"Different model or construction at {key}")
        pair = by_case.setdefault(name, {})
        pair[kind] = (row["fingerprint"], row["data_seed"], row["active"], row["group"])
    if any(set(p) != {"exact", "second"} or p["exact"] != p["second"] for p in by_case.values()):
        raise ValueError("Both constructions must use the same underlying data and active variables")
    files = sorted((root / "knockoff").glob("knockoff*.jsonl"))
    counts, _ = summarize([p for p in files if p.name.split(".")[0] == "knockoff"])
    scale = 10 if panel == "balanced" else 1
    if len(counts) != 8 or any(r["n"] * scale != r["expected"] for r in counts):
        raise ValueError("Incomplete Table 10 strata")
    write_csv(dest / MODEL_COUNTS, counts)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", nargs="+", type=Path, default=[Path("results")])
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    args = parser.parse_args()
    files = [f for root in args.root for f in sorted((root / "knockoff").glob("*.jsonl"))]
    table, examples = summarize(files)
    args.out.mkdir(exist_ok=True, parents=True)
    if not table:
        raise ValueError("No signed statistics to check")
    with (args.out / "knockoff_counts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    (args.out / "knockoff_examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    for r in table:
        print(
            r["method"],
            r["group"],
            r["construction"],
            r["nominal"],
            r["nonempty"],
            r["n"],
            round(r["fdr"], 4),
            round(r["power"], 4),
        )


if __name__ == "__main__":
    main()
