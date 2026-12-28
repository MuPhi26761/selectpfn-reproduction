"""Verify the decisions in Tables 4, 11 and 18 from per-variable probabilities.

The same 9,720 simulations are evaluated after the two seed-zero training
schedules. Use the ordered active indices to identify the interaction pair
after feature permutation. A tie at one half is excluded in the primary rule.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

from scripts.budget_panel import selected
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

FILE = "standard_support.csv"
MODEL = "main-0"


def decisions(row):
    p, q, order = row["p"], row["q"], row["active"]
    active = set(order)
    if (
        len(q) != p
        or not all(0 <= score <= 1 for score in q)
        or len(order) != len(active)
        or not 0 < len(active) < p
        or not all(type(j) is int and 0 <= j < p for j in active)
    ):
        raise ValueError("Invalid support probabilities or active columns")
    chosen = {j for j, score in enumerate(q) if score > 0.5}
    ties = {j for j, score in enumerate(q) if score == 0.5}
    exact = int(chosen == active)
    fnr = len(active - chosen) / len(active)
    fpr = len(chosen - active) / (p - len(active))
    if (
        sorted(chosen) != row["indices"]
        or len(chosen) != row["selected"]
        or exact != row["exact"]
        or abs(fnr - row["fnr"]) > 1e-12
        or abs(fpr - row["fpr"]) > 1e-12
        or not math.isfinite(row["fnr"] + row["fpr"])
    ):
        raise ValueError("Support decisions disagree with the recorded probabilities")
    pair = None
    if row["design"] == "C":
        if len(order) != 6:
            raise ValueError("Expected the six active variables of design C")
        x, y = [int(j in chosen) for j in order[2:4]]
        pair = x + y
        if (row["hit3"], row["hit4"], row["hit34"]) != (x, y, pair / 2):
            raise ValueError("Inconsistent interaction pair in design C")
    return dict(
        exact=exact,
        fnr=fnr,
        fpr=fpr,
        ties=len(ties),
        inclusive=int((chosen | ties) == active),
        pair=pair,
    )


def summary(group, pairs, draws):
    primary = [a for a, _ in pairs]
    adapted = [b for _, b in pairs]
    changes = [a["exact"] - b["exact"] for a, b in pairs]
    ci = bootstrap(changes, ("standard-support", group), draws)
    total = sum(changes)
    if not math.isclose(ci["estimate"], total / len(pairs), abs_tol=1e-12):
        raise ValueError("Paired exact-recovery contrast changed")
    counts = [r["pair"] for r in primary if r["pair"] is not None]
    return dict(
        group=group,
        cases=len(primary),
        exact=sum(r["exact"] for r in primary),
        exact_rate=sum(r["exact"] for r in primary) / len(primary),
        fnr=math.fsum(r["fnr"] for r in primary) / len(primary),
        fpr=math.fsum(r["fpr"] for r in primary) / len(primary),
        tied_cases=sum(r["ties"] > 0 for r in primary),
        tied_columns=sum(r["ties"] for r in primary),
        inclusive_exact=sum(r["inclusive"] for r in primary),
        interaction_cases=len(counts),
        both=counts.count(2),
        one=counts.count(1),
        neither=counts.count(0),
        adapted_exact=sum(r["exact"] for r in adapted),
        gained=changes.count(1),
        lost=changes.count(-1),
        difference=ci["estimate"],
        lo=ci.get("lo"),
        hi=ci.get("hi"),
    )


def compare(raw, baseline, cases, headers, draws=2000):
    groups = defaultdict(list)
    for c in cases:
        rows = [json.loads(source[c.key]) for source in (raw, baseline)]
        for r, h in zip(rows, headers, strict=True):
            if (
                any(r[k] != v for k, v in c.metadata().items())
                or not r["fingerprint"]
                or r["model"] != h["sha256"][:16]
                or r["step"] != h["step"]
                or r["method"] != MODEL
                or any(r[k] != rows[0][k] for k in ("active", "fingerprint"))
            ):
                raise ValueError("Different simulation or checkpoint in support comparison")
        pairs = tuple(map(decisions, rows))
        groups["all"].append(pairs)
        groups[f"{c.design}-{c.n}"].append(pairs)
    return [summary(name, data, draws) for name, data in groups.items()]


def evaluate(primary, extended, out):
    cases = tuple(grid("support"))
    tags = tuple(c.key for c in cases)
    h, data = selected(primary, "support", MODEL, tags, strict=True)
    if len(data) != len(tags):
        return []
    b, prior = selected(extended, "support", MODEL, tags, strict=True)
    if not prior:
        return []
    if len(prior) != len(tags) or len(tags) != 9720:
        raise ValueError("Incomplete paired support grid")
    for meta, step, cells in [(h, 80000, 350000), (b, 4000, 16000)]:
        if (
            meta["step"] != step
            or meta["full_schedule"] != (step == 80000)
            or meta["config"]["seed"] != 0
            or meta["config"]["cells"] != cells
            or meta["device"] != "mlx"
            or meta["precision"] != "bf16"
        ):
            raise ValueError("Unexpected settings for the support comparison")
    if h["sha256"] == b["sha256"] or h["config"]["model"] != b["config"]["model"]:
        raise ValueError("Expected distinct fitted weights with the same architecture")
    rows = compare(data, prior, cases, (h, b))
    if (
        len(rows) != 19
        or rows[0]["cases"] != 9720
        or any(r["cases"] != 540 for r in rows[1:])
        or rows[0]["interaction_cases"] != 1620
    ):
        raise ValueError("Incomplete design and sample-size cells")
    write_csv(out / FILE, rows)
    return [dict(panel="standard_support", cases=len(data), planned=9720, complete=True)]
