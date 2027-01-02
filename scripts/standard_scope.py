"""Identify the table metrics for which main-0 is the focal network.

Classify requirements using the registered estimands, never the numerical
outcome. Shared entries across tables are intentionally counted as printed.
"""

from __future__ import annotations

from collections import Counter

from selectpfn.aggregate import PAIRS


def requirement(table, row, metric):
    """Return the extra comparison required for a standard-model entry."""
    if table in PAIRS and row.startswith("main-0-vs-"):
        method = row.removeprefix("main-0-vs-")
        if ("main-0", method) not in PAIRS[table]:
            raise ValueError(f"Unknown comparison {row}")
        if metric == "holm":
            return "family", ("main" if table == 15 else "low"), ""
        return "paired", ("main" if table == 15 else "low"), method
    if row == "main-0":
        if table == 9 and metric in ("bma_tab", "oracle_tab_s0", "exceed", "worst"):
            return "paired", "prediction", "tab_all"
        if table == 13 and metric == "tab_ratio":
            return "paired", "response", "tab_all"
        return "standard", "", ""
    if metric == "main-0" or metric.startswith("main-0_"):
        return "standard", "", ""
    return None


def scope(metrics, jobs):
    """Count complete comparison inputs separately from actual final-model results."""
    lookup = {(r["study"], r["method"]): r for r in jobs}
    if len(lookup) != len(jobs):
        raise ValueError("Repeated study job")

    def ready(study, method):
        row = lookup[study, method]
        if row["status"] == "complete":
            if int(row["records"]) != int(row["expected"]) or not int(row["expected"]):
                raise ValueError("Invalid completed grid")
            if row["required_step"] and row["observed_step"] != row["required_step"]:
                raise ValueError("Wrong training endpoint")
            return True
        return False

    details = []
    for r in metrics:
        t, row, metric = r["table"], r["row"], r["metric"]
        req = requirement(t, row, metric)
        if not req:
            continue
        category, study, method = req
        if category == "family":
            others = sorted({m for pair in PAIRS[t] for m in pair if m != "main-0"})
            reference_complete = all(ready(study, m) for m in others)
            method = " ".join(others)
        else:
            reference_complete = category == "standard" or ready(study, method)
        if (r["complete"] and not reference_complete) or (r["all_match"] and not r["complete"]):
            raise ValueError(f"Inconsistent scope at {t}/{row}/{metric}")
        details.append(
            dict(
                table=t,
                row=row,
                metric=metric,
                requirement=category,
                reference_study=study,
                reference_method=method,
                reference_complete=reference_complete,
                result_complete=r["complete"],
                matches_at_print_precision=r["all_match"],
            )
        )
    return details


def interval_summary(rows, diagnostics):
    """Reconcile complete main-0 results with the paper's paired bounds, retaining repeated tables."""
    completed = {(int(r["table"]), r["row"], r["metric"]) for r in rows if r["result_complete"] is True}
    selected = {}
    for r in diagnostics:
        key = (int(r["table"]), r["row"], r["metric"])
        if key not in completed:
            continue
        if key in selected or r["interval_relation"] not in {"disjoint", "overlap", "rounding dependent"}:
            raise ValueError(f"Unknown or repeated interval at {key}")
        if (
            type(r["triple_match"]) is not bool
            or type(r["estimate_match"]) is not bool
            or (r["triple_match"] and not r["estimate_match"])
        ):
            raise ValueError(f"Inconsistent printed interval at {key}")
        selected[key] = r
    pairs = [
        r
        for (t, name, key), r in selected.items()
        if t in PAIRS and name.startswith("main-0-vs-") and key == "delta"
    ]
    relations = Counter(r["interval_relation"] for r in selected.values())
    return dict(
        count=len(selected),
        overlap=relations["overlap"],
        disjoint=relations["disjoint"],
        rounding=relations["rounding dependent"],
        points=sum(r["estimate_match"] for r in selected.values()),
        triples=sum(r["triple_match"] for r in selected.values()),
        pairs=len(pairs),
        paired_positive=sum(float(r["paper"]) > 0 and float(r["measured"]) > 0 for r in pairs),
        paired_overlap=sum(r["interval_relation"] == "overlap" for r in pairs),
        paired_separate=sum(r["interval_relation"] == "disjoint" for r in pairs),
    )


def interval_note(rows, source):
    """Describe direction separately from matching at published precision."""
    from scripts.design_contributions import interval_diagnostics

    counts = interval_summary(rows, interval_diagnostics(source))
    if not counts["count"]:
        return []
    lines = ["### Do the differences between methods agree?", ""]
    if counts["pairs"]:
        lines += [
            f"Of the **{counts['pairs']} complete paired AUPRC comparisons** for the standard model in "
            f"Tables 15 and 20, **{counts['paired_positive']}** favor SelectPFN on average in both "
            "studies. Allowing for the precision of the published figures, the intervals overlap in "
            f"{counts['paired_overlap']} cases and are disjoint in {counts['paired_separate']}. These "
            "comparisons precede the Holm correction across the full family.",
            "",
        ]
    lines += [
        f"In total, **{counts['count']} complete metrics for the standard model** have a point estimate "
        "and two numerical bounds. I count each published row, including results repeated across tables. "
        "I regenerated the simulations independently.",
        "",
        "| Interval comparison | Count |",
        "|---|---:|",
        f"| Overlap regardless of rounding | {counts['overlap']} |",
        f"| Disjoint regardless of rounding | {counts['disjoint']} |",
        f"| Conclusion depends on rounding | {counts['rounding']} |",
        "",
        f"At the paper’s precision, {counts['points']} of these {counts['count']} point estimates agree. "
        f"In **{counts['triples']}** cases, both bounds also agree. The [interval "
        "details](verification/interval_diagnostics.csv) cover all methods. Overlap is descriptive and "
        "cannot establish equivalence between the studies.",
        "",
    ]
    return lines


def note(rows, jobs, metrics):
    counts = Counter((r["requirement"], r["reference_complete"]) for r in rows)
    primary = [r for r in jobs if r["method"] == "main-0"]
    queries = sum(int(r["expected"]) for r in primary)
    complete = sum(r["result_complete"] for r in rows)
    matched = sum(r["matches_at_print_precision"] for r in rows)
    direct, paired = counts["standard", True], counts["paired", True]
    pending, family = counts["paired", False], counts["family", False] + counts["family", True]
    controls = sorted(
        {
            r["reference_method"]
            for r in rows
            if r["requirement"] == "paired" and not r["reference_complete"]
        }
    )
    finished = len(primary) == 9 and all(r["status"] == "complete" for r in primary)
    verb = "cover" if finished else "call for"
    if finished:
        remaining = [r for r in rows if not r["result_complete"]]
        missing = Counter(r["requirement"] for r in remaining)
        details = []
        if missing["paired"]:
            details.append(
                f"{missing['paired']} metrics still depend on comparisons with a reference method across "
                "all cases."
            )
        if missing["family"]:
            details.append(
                f"{missing['family']} Holm-adjusted values require every test in their family, including "
                "those for the large network."
            )
        if missing["standard"]:
            details.append(f"{missing['standard']} direct measurements still need verification.")
        status = (
            f"All nine evaluation series for this model are complete. Of the **{complete} metrics** "
            f"computed at the reference sample sizes, **{matched}** agree at the published precision, "
            "including uncertainty."
        )
        if remaining:
            status += f" **{len(remaining)} metrics** remain incomplete. " + " ".join(details)
    else:
        status = (
            f"With the available references, I can examine {direct + paired} metrics once the "
            "corresponding evaluations of the standard model are complete. The main report currently "
            f"includes **{complete}** at the reference sample sizes, of which **{matched}** agree at the "
            "displayed precision, including uncertainty."
        )
    if controls:
        status += " The incomplete comparisons involve " + ", ".join(f"`{m}`" for m in controls) + "."
    return [
        "",
        "## Which table entries depend on the standard model with seed 0?",
        "",
        f"The {len(primary)} test series for this model {verb} {queries:,} evaluations, counting "
        "selection and prediction on shared datasets separately. The [breakdown by "
        f"metric](verification/standard_scope.csv) lists **{len(rows)} metrics across "
        f"{len({r['table'] for r in rows})} tables** that focus on the standard model. The paper’s "
        f"{metrics} metrics include results repeated across tables. I group each estimate with its "
        "interval or standard error where available. I exclude sample counts and the parameters in "
        "Table 14.",
        "",
        "| Additional data needed beyond the final weights and their evaluations | Metrics |",
        "|---|---:|",
        f"| No comparison method needed | {direct} |",
        f"| Comparison with all reference cases available | {paired} |",
        f"| Comparison with missing reference cases | {pending} |",
        f"| Holm correction across the full family, including the large network | {family} |",
        "",
        status + " I exclude reduced runs and intermediate measurements from this count.",
        "",
    ]
