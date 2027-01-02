"""Build the reproduction report from verified snapshot records."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from scripts.release_status import filehash, load, read, summarize_metrics
from scripts.standard_scope import interval_note, scope
from scripts.standard_scope import note as scope_note
from selectpfn.report import write_csv


def num(x, precision=0):
    return f"{float(x):,.{precision}f}"


def training_guide(training, saved):
    """Keep the two main-0 schedules and the units of work distinct."""
    plan = {r["profile"]: r for r in training if r["model"] == "main-0"}
    lines = [
        "## Main and reduced training runs",
        "",
        "At each step, the network processes a batch of simulated tables. It learns to identify active "
        "variables and predict the response for new rows, then updates its weights once. The number of "
        "cells in a table is the number of rows times the number of predictors. The number of tables in a "
        "batch depends on their size.",
        "",
        "The two runs below use the same architecture and random seed. Each has its own weights and step "
        "counter. I count their steps separately.",
        "",
        "| Training run for `main-0` | Verified steps | Planned steps | Target cells per batch | Tables seen |",
        "|---|---:|---:|---:|---:|",
    ]
    for profile, title in (("paper", "Main"), ("budget", "Reduced")):
        row = plan[profile]
        state = saved.get((profile, "main-0"))
        target = int(row["updates"])
        if state and (
            int(state["steps"]) != target
            or not 0 <= int(state["step"]) <= target
            or (state["complete"] == "True") != (int(state["step"]) == target)
        ):
            raise ValueError(f"Inconsistent main-0 checkpoint for {profile}")
        step, tasks = (num(state["step"]), num(state["tasks"])) if state else ("—", "—")
        lines.append(f"| {title} | {step} | {num(target)} | {num(row['target_cells'])} | {tasks} |")
    fraction = 100 * int(plan["budget"]["cells"]) / int(plan["paper"]["cells"])
    lines.extend(
        [
            "",
            "Over the full [training schedule](budget/training.csv), the reduced standard model processes "
            f"about {num(fraction, 2)}% as many cells as the main model. Runtime also depends on the "
            "dimensions of each table.",
            "",
            "I count a training run as complete once I have verified the weights at its final planned "
            "step. An evaluation is complete once I have measured every case. A model can have several "
            "evaluations. I assess agreement with the paper separately.",
            "",
        ]
    )
    return lines


def adapted_training(training, saved):
    """Count distinct training runs independently of seeds, test panels and saved milestones."""
    groups = [
        ("Standard model, seeds 0, 1 and 2", [f"main-{i}" for i in range(3)]),
        ("Large network", ["large"]),
        ("Modified simulation mixture", ["ablation"]),
        (
            "Interaction frequency, Table 6",
            [f"omega-{w:02d}-{s}" for w in (0, 1, 3, 12, 30) for s in range(2 if w else 1)],
        ),
        ("Knockoff+ controls", ["knockoff"]),
        ("Gaussian processes, standard network", ["gp"]),
        ("Gaussian processes, large network", ["gp-large"]),
    ]
    names = {m for _, models in groups for m in models}
    plan = {(r["profile"], r["model"]): r for r in training if r["profile"] in ("paper", "budget")}
    if set(plan) != {(k, m) for k in ("paper", "budget") for m in names} or len(plan) != sum(
        r["profile"] in ("paper", "budget") for r in training
    ):
        raise ValueError("Missing or repeated training plan")
    lines = [
        "",
        "### What do the 17 reduced training runs cover?",
        "",
        "Each row groups models with the same schedule. The last two columns give planned steps per "
        "model. The original batch target is 350,000 cells, halfway through the paper’s range of 300,000 "
        "to 400,000. I assumed the mixture variant follows the standard schedule. For knockoff+, I used "
        "the upper end of the range of 50,000 to 60,000 steps.",
        "",
        "| Family | Reduced runs completed | Reduced steps | Reference steps |",
        "|---|---:|---:|---:|",
    ]
    for label, models in groups:
        ready = 0
        adapted, original = [int(plan[p, models[0]]["updates"]) for p in ("budget", "paper")]
        for m in models:
            for profile, target, cells in (("paper", original, 350000), ("budget", adapted, 16000)):
                entry = plan[profile, m]
                if (
                    int(entry["updates"]) != target
                    or int(entry["target_cells"]) != cells
                    or 20 * adapted != original
                ):
                    raise ValueError(f"Different training plans for {m}")
            state = saved.get(("budget", m))
            if not state:
                continue
            k = int(state["step"])
            if (
                int(state["steps"]) != adapted
                or not 0 <= k <= adapted
                or state["complete"] != str(k == adapted)
            ):
                raise ValueError(f"Inconsistent budget checkpoint for {m}")
            ready += k == adapted
        lines.append(f"| {label} | {ready} / {len(models)} | {num(adapted)} | {num(original)} |")
    lines.extend(
        [
            "",
            "The two standard Gaussian process evaluations use weights saved at two points in the same "
            "run. I track the main model with batches of 350,000 cells and the additional 100,000-step "
            "small-batch Gaussian process run separately.",
        ]
    )
    return lines


def extension_guide(jobs, coverage):
    """Count complete test sets while keeping their smaller prefixes out of the totals."""
    plan = {(r["study"], r["method"]): r for r in jobs if r["role"] == "model"}
    done = set()
    initial = total = 0
    for row in coverage:
        key = row["study"], row["method"]
        if key not in plan or row["records"] != row["expected"]:
            continue
        job = plan[key]
        if (
            key in done
            or job["complete"] != "True"
            or job["paper"] != row["records"]
            or job["update"] != row["step"]
            or not job["weights"]
            or job["weights"] != row["sha256"]
        ):
            raise ValueError(f"Inconsistent test extension at {key}")
        done.add(key)
        initial += int(job["observed"])
        total += int(row["records"])
    if not done:
        return []
    return [
        "",
        f"**{len(done)} of {len(plan)} evaluations** also reached the [paper’s test "
        f"counts](extended/coverage.csv) using the same reduced model weights. They cover {num(total)} "
        f"observations, including {num(initial)} already counted in the initial tests. One case evaluated "
        "on two models counts as two observations. Extending the tests requires no additional training.",
    ]


def seed_table(comparisons):
    """Include a Table 11 row only after all three fits have the full test size for it."""
    data = {
        (r["metric"], r["row"], r["statistic"]): r
        for r in comparisons
        if r["table"] == "11" and r["kind"] == "performance"
    }
    results = []
    for metric, cases, title in (
        ("auprc", 7200, "Overall AUPRC"),
        ("exact", 7200, "Exact recovery"),
        ("C", 1800, "AUPRC on design C"),
        ("ece", 10000, "Calibration error"),
        ("exact_C800", 540, "Exact recovery on C at 800 rows"),
    ):
        models = [data.get((metric, f"main-{seed}", "estimate")) for seed in range(3)]
        if not all(r and r["measured"] and r["available"] == str(cases) for r in models):
            continue
        if any(int(r["expected"]) != cases or r["coverage"] != "reduced" for r in models):
            raise ValueError(f"Different training or test scale at {metric}")
        values = [float(r["measured"]) for r in models]
        if not all(0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid seed estimate at {metric}")
        ours = []
        paper = []
        for stat, measure in [("estimate", statistics.mean), ("sd", statistics.stdev)]:
            row = data[metric, "mean", stat]
            if (
                int(row["available"]) != 3 * cases
                or int(row["expected"]) != 3 * cases
                or row["coverage"] != "reduced"
                or not math.isclose(float(row["measured"]), measure(values), abs_tol=1e-12)
            ):
                raise ValueError(f"Inconsistent Table 11 {stat} at {metric}")
            ours.append(num(row["measured"], 5 if metric == "ece" else 4))
            paper.append(row["published"])
        results.append(f"| {title} | {num(cases)} | {' ± '.join(ours)} | {' ± '.join(paper)} |")
    if not results:
        return []
    return [
        "",
        "### How much do the three standard training runs vary?",
        "",
        "[Table 11](extended/comparison.csv) compares seeds 0, 1 and 2. Each row below has the paper’s "
        "test counts for all three reduced networks. I report the mean and standard deviation of the "
        "three estimates. The published value of 0.000 reflects rounding.",
        "",
        "| Metric | Datasets per seed | Reduced · 4,000 steps | Paper · 80,000 steps |",
        "|---|---:|---:|---:|",
        *results,
        "",
        "Seed 0 alone at 80,000 steps lets me evaluate the reference network. Measuring the variability "
        "reported in the paper also requires seeds 1 and 2 at the same scale.",
    ]


def calibration_row(rows, model, cases):
    """Reconcile the pooled metrics in Table 8 with the ten observable groups of Table 17."""
    header = {r["metric"]: r for r in rows if r["table"] == "8" and r["row"] == model}
    strata = [
        r
        for r in rows
        if r["table"] == "17" and r["metric"] == model and r["row"].startswith(("n=", "p=", "dependence="))
    ]
    if set(header) != {"ece", "deviation", "auprc", "within"} or len(header) + len(strata) != 14:
        raise ValueError(f"Incomplete calibration report for {model}")
    if len({r["row"] for r in strata}) != 10 or any(
        int(r["available"]) != cases or int(r["expected"]) != 10000 for r in [*header.values(), *strata]
    ):
        raise ValueError("Mixed calibration panels")
    ece, maximum, auprc, within = (
        float(header[k]["measured"]) for k in ("ece", "deviation", "auprc", "within")
    )
    deviations = [float(r["measured"]) for r in strata]
    if not (0 <= ece <= maximum <= 1 and 0 <= auprc <= 1 and all(0 <= d <= 1 for d in deviations)):
        raise ValueError("Invalid calibration scale")
    if sum(d <= 0.05 for d in deviations) != within:
        raise ValueError("Calibration groups disagree with the overall count")
    return f"{num(ece, 5)} | {num(maximum, 5)} | {num(auprc, 4)} | {int(within)} / 10"


def calibration_sensitivity(out, job, values, evidence):
    """Bind the final tie check to the same inputs as the published estimates."""
    root = out / "verification"
    proof = load(root / "final_calibration.json")
    summary = proof["summary"]
    if (
        not proof["checked_report"]
        or proof["step"] != int(job["step"])
        or proof["model"] != job["sha256"]
        or proof["tasks"] != int(job["records"])
        or proof["details_sha256"] != filehash(out / "report/details.json")
        or summary["observable"] != 10
    ):
        raise ValueError("Final calibration audit belongs to a different run")
    for kind in (
        "calibration_strata",
        "calibration_latent",
        "calibration_bins",
        "calibration_ties",
        "reliability",
    ):
        filename = f"final_{kind}.csv"
        if (
            filehash(root / "panels" / filename) != proof["tables_sha256"][filename]
            or evidence.get(filename) != proof["tables_sha256"][filename]
        ):
            raise ValueError(f"Unverified calibration audit table {filename}")
    expected = (
        f"{num(summary['ece'], 5)} | {num(summary['deviation'], 5)}"
        f" | {num(summary['auprc'], 4)} | {summary['within']} / 10"
    )
    rows = read(root / "panels/final_calibration_strata.csv")
    robust = sum(float(r["max_over_ties"]) <= 0.05 for r in rows)
    figure = proof["figure4"]
    if (
        expected != values
        or len(rows) != 10
        or len({r["group"] for r in rows}) != 10
        or robust != summary["robust_groups"]
        or robust > summary["within"]
        or not summary["deviation"] <= summary["max_over_ties"] <= 1
    ):
        raise ValueError("Final calibration results and sensitivity analysis disagree")
    return [
        "",
        f"Some of the final model’s {num(summary['pairs'])} probabilities are tied. Reordering ties at "
        f"bin boundaries can raise the maximum overall gap to {num(summary['max_over_ties'], 5)}. In "
        f"{robust} of the [10 strata](verification/panels/final_calibration_strata.csv), the gap stays at "
        "or below 0.05 for any ordering. The [per-bin "
        "calculations](verification/panels/final_calibration_ties.csv) give the bounds. A separate check "
        "[varies the number of bins](verification/panels/final_calibration_bins.csv).",
        "",
        "[Figure 4](verification/panels/final_reliability.csv) uses ten bins of width 0.1. From its "
        f"points and error bars, I reconstructed {num(figure['paper_pairs'])} probabilities for the "
        f"paper, including {num(figure['paper_positives'])} active variables. My 10,000 simulations "
        f"yielded {num(summary['pairs'])} probabilities, including {num(summary['positives'])} active "
        "variables. The samples differ even with the same number of simulations. With these bins, the "
        f"weighted mean error is {num(figure['equal_width_ece'], 6)} here and approximately "
        f"{num(figure['paper_equal_width_ece'], 6)} in the figure. Both values depend on binning and "
        "should be read separately from the ECE in Table 8.",
        "",
        "The [remaining rows of Table 17](verification/panels/final_calibration_latent.csv) describe 16 "
        "strata defined by the simulator. The rows for zero signal, the null family and zero active "
        "variables cover the same cases. I exclude these strata from the count of 10 observable strata.",
    ]


def calibration_table(out, manifest):
    """Read only the matched coverage and estimates of the current archive."""
    names = {
        "output/budget/report": "Reduced",
        "output/extended": "Reduced",
        "output/interim": "Intermediate",
        "output/report": "Main",
    }
    data = {x["report"]: x["report_sha256"] for x in [manifest, *manifest["secondary"]]}
    results = []
    sensitivity = []
    for folder, title in names.items():
        if folder not in data:
            continue
        path = out / folder.removeprefix("output/")
        for filename in ("coverage.csv", "comparison.csv"):
            if filehash(path / filename) != data[folder][filename]:
                raise ValueError(f"Unverified calibration inputs in {folder}")
        rows = [r for r in read(path / "comparison.csv") if r["statistic"] == "estimate"]
        for job in read(path / "coverage.csv"):
            if job["study"] != "calibration" or job["method"] not in ("main-0", "large"):
                continue
            n = int(job["records"])
            if n not in (1000, 10000):
                continue
            model = job["method"]
            values = calibration_row(rows, model, n)
            if folder == "output/report" and model == "main-0" and int(job["step"]) == 80000 and n == 10000:
                sensitivity = calibration_sensitivity(out, job, values, manifest["panels"]["files"])
            results.append(f"| {title} · {model} | {num(job['step'])} | {num(n)} | {values} |")
    if not results:
        return []
    return [
        "",
        "### Do predicted probabilities match observed frequencies?",
        "",
        "Tables 8 and 17 group variables by predicted probability into ten bins whose counts differ by at "
        "most one. Expected calibration error (ECE) is the weighted mean absolute difference between "
        "predicted probability and observed frequency. The maximum is the largest such difference. An ECE "
        "of 0.01 corresponds to one percentage point.",
        "",
        "| Run | Steps | Cases | ECE | Maximum | AUPRC | Strata within ±0.05 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "The last column counts strata defined by row count, predictor count or dependence between "
        "predictors in which the gap in every bin is at most 0.05. The paper reports an ECE of 0.0005 and "
        "an AUPRC of 0.691 for the final standard model. Here, AUPRC ranks variables across all cases "
        "together. Table 1 averages the AUPRC computed separately for each case.",
        *sensitivity,
    ]


def knockoff_context(rows, results, folder):
    """Keep unconditional false discovery rates separate from rates after a nonempty selection."""
    seen = set()
    example = None
    for r in rows:
        group, kind = r["group"], r["construction"]
        level = {"0.1": "10", "0.2": "20"}[r["nominal"]]
        key = group, kind, level
        n, positive = int(r["n"]), int(r["nonempty"])
        if (
            r["method"] != "knockoff"
            or group not in ("small", "big")
            or kind not in ("exact", "second")
            or key in seen
            or not 0 <= positive <= n
            or n <= 0
        ):
            raise ValueError("Invalid Table 10 selection counts")
        seen.add(key)
        share = positive / n
        conditional = float(r["mean_fdp_conditional"]) if positive else 0
        if (
            not 0 <= conditional <= 1
            or not math.isclose(share, float(r["fraction_nonempty"]))
            or not math.isclose(share * conditional, float(r["fdr"]), abs_tol=1e-12)
            or float(r["power"]) > share + 1e-12
        ):
            raise ValueError("Invalid conditional Table 10 rate")
        for field in ("fdr", "power"):
            primary = results["10", f"{group}-{kind}-knockoff", f"{field}_{level}"]
            if int(primary["available"]) != n or not math.isclose(
                float(primary["measured"]), float(r[field]), abs_tol=1e-12
            ):
                raise ValueError("Table 10 does not match reconstructed decisions")
        if key == ("big", "exact", "10") and positive:
            example = n, positive, conditional, float(r["fdr"])
    if len(seen) != 8:
        raise ValueError("Incomplete Table 10 selection counts")
    if example is None:
        return []
    n, positive, conditional, fdr = example
    return [
        "",
        "With 20 active variables, known covariance and a 10% threshold, the network selects at least one "
        f"variable on [{num(positive)} of {num(n)} datasets]({folder}/knockoff_selection_counts.csv) "
        f"({num(100 * positive / n, 2)}%). Among these nonempty selections, the mean false discovery "
        f"proportion is {num(100 * conditional, 2)}%. Including datasets with no selection gives an FDR "
        f"of {num(100 * fdr, 2)}%. Power also includes datasets with no selection.",
    ]


def knockoff_table(values, extended, out=None, manifest=None):
    """Compare FDR and power without pooling the two constructions on the same data."""
    groups = [("small", 3200, "5 to 8"), ("big", 1600, "20")]
    kinds = [("exact", "Exact"), ("second", "Estimated")]
    jobs = [
        (f"{group}-{kind}-knockoff", target, size, label, level)
        for group, target, size in groups
        for kind, label in kinds
        for level in ("10", "20")
    ]

    def ready(source, scale):
        for name, target, _, _, level in jobs:
            for key in ("fdr_", "power_"):
                r = source.get(("10", name, key + level))
                if not r or r["measured"] == "" or int(r["available"]) != target // scale:
                    return False
                if int(r["expected"]) != target or not 0 <= float(r["measured"]) <= 1:
                    raise ValueError(f"Inconsistent Table 10 estimate at {name}")
        return True

    if not ready(values, 10):
        return []
    full = ready(extended, 1)
    chosen = extended if full else values
    scale = 1 if full else 10
    lines = [
        "",
        "### False discoveries and power with knockoff+",
        "",
        "The network for Table 10 received 3,000 updates. The paper specifies 50,000 to 60,000 steps. I "
        f"tested both knockoff constructions on the same {num(4800 // scale)} datasets. The exact "
        "construction uses the known covariance. The other estimates it.",
        "",
        "FDR is the mean false discovery proportion, with a value of zero for empty selections. Power "
        "measures the fraction of active variables recovered. At a 10% threshold, knockoff+ must select "
        "at least ten variables whenever it selects any. With at most eight active variables, every "
        "nonempty selection therefore contains errors.",
        "",
        "| Active variables | Construction | Cases | Threshold | FDR | Paper | Power | Paper |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, target, size, label, level in jobs:
        cells = [size, label, num(target // scale), f"{level}%"]
        for metric in ("fdr_" + level, "power_" + level):
            row = chosen["10", name, metric]
            if row["published"] != values["10", name, metric]["published"]:
                raise ValueError("Mismatched Table 10 target")
            cells.extend((num(row["measured"], 4), row["published"]))
        lines.append("| " + " | ".join(cells) + " |")
    if manifest is not None:
        from scripts.knockoff_audit import MODEL_COUNTS

        folder = "extended" if full else "budget/report"
        reports = {s["report"]: s["report_sha256"] for s in manifest["secondary"]}
        digest = reports.get("output/" + folder, {}).get(MODEL_COUNTS)
        if digest:
            path = out / folder / MODEL_COUNTS
            if filehash(path) != digest:
                raise ValueError("Unverified Table 10 selection counts")
            lines.extend(knockoff_context(read(path), chosen, folder))
    return lines


def large_comparison(snapshots):
    """Compare the two reduced architectures on common grids without assuming equal training lengths."""
    data = []
    for n, folder, records in snapshots:
        totals = [
            r
            for r in records
            if r["table"] == "1"
            and r["row"] in ("main-0", "large")
            and r["metric"] == "auprc"
            and r["statistic"] == "estimate"
        ]
        if len(totals) != 2 or any(r["available"] != str(n) or not r["measured"] for r in totals):
            continue
        comparison = [
            r
            for r in records
            if r["table"] in ("2", "15") and r["row"] == "large-vs-main-0" and r["metric"] == "delta"
        ]
        pairs = {(r["table"], r["statistic"]): r["measured"] for r in comparison}
        if (
            n not in (720, 7200)
            or len(pairs) != 6
            or len(comparison) != 6
            or any(
                r["available"] != str(n) or r["expected"] != "7200" or r["reduced"] != "True"
                for r in [*totals, *comparison]
            )
            or any(pairs["2", s] != pairs["15", s] for s in ("estimate", "lo", "hi"))
        ):
            raise ValueError("Invalid reduced comparison in Tables 1, 2 and 15")
        base = {r["row"]: float(r["measured"]) for r in totals}
        diff, lo, hi = (float(pairs["2", s]) for s in ("estimate", "lo", "hi"))
        if not lo <= diff <= hi or not math.isclose(diff, base["large"] - base["main-0"], abs_tol=1e-12):
            raise ValueError("Inconsistent change with the larger model")
        data.append(
            f"| [{num(n)}]({folder}/comparison.csv) | {num(base['main-0'], 4)} | {num(base['large'], 4)} "
            f"| {num(diff, 4)} [{num(lo, 4)}, {num(hi, 4)}] |"
        )
    if not data:
        return []
    return [
        "",
        "### How much does the large reduced model gain on the same datasets?",
        "",
        "The reduced standard model uses 4,000 steps and the large network uses 6,000. The AUPRC "
        "difference compares runs that differ in both architecture and duration. Each test dataset counts "
        "once in the paired 95% interval.",
        "",
        "| Shared datasets | Standard | Large network | Large minus standard |",
        "|---:|---:|---:|---:|",
        *data,
        "| Paper · 7,200 | 0.754 | 0.771 | 0.017 [0.016, 0.018] |",
        "",
        "Tables 2 and 15 report the same contrast. The paper uses 80,000 and 120,000 steps.",
    ]


def final_change(initial, full, grid):
    """Compare two checkpoints from one fit on the same held-out cases."""
    titles = {
        "auprc": "AUPRC",
        "auroc": "AUROC",
        "tpr": "Recall",
        "fdp": "False discovery proportion",
        "exact": "Exact recovery",
    }
    initial = [
        row
        for row in initial
        if row["study"] == "main"
        and row["group"] == "all"
        and row["step"] == "80000"
        and row["baseline"] == "48067"
    ]
    full = [row for row in full if row["method"] == "paper-80000" and row["baseline"] == "paper-48067"]
    lookup = {
        (row["method"], row["metric"]): row
        for row in grid
        if row["group"] == "all" and row["method"] in {"paper-80000", "paper-48067"}
    }
    if not initial and not full:
        if ("paper-80000", "auprc") in lookup and ("paper-48067", "auprc") in lookup:
            raise ValueError("Missing paired training comparison")
        return []
    if not initial or bool(full) != (("paper-80000", "auprc") in lookup):
        raise ValueError("Final comparison does not match the available cases")
    for group, n, column in ((initial, 720, "initial"), (full, 7200, "full")):
        if not group:
            continue
        if len(group) != len(titles) or {r["metric"] for r in group} != set(titles):
            raise ValueError("Missing or repeated final metric")
        for r in group:
            base, value, delta, lo, hi = (
                float(r[key]) for key in ("baseline_value", "value", "estimate", "lo", "hi")
            )
            if (
                int(r["cases"]) != n
                or r.get("effect", "difference") != "difference"
                or not (0 <= base <= 1 and 0 <= value <= 1 and -1 <= lo <= delta <= hi <= 1)
                or not math.isclose(value - base, delta, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError("Invalid paired final estimate")
            for name, point in (("paper-80000", value), ("paper-48067", base)):
                ref = lookup.get((name, r["metric"]))
                if ref is None and name == "paper-80000" and not full:
                    continue
                if (
                    ref is None
                    or int(ref[column + "_cases"]) != n
                    or not math.isclose(float(ref[column]), point, abs_tol=1e-12, rel_tol=0)
                ):
                    raise ValueError("Paired estimates differ from the main grid")
    source = "full_main_contrasts" if full else "checkpoint_pairs"
    n = 7200 if full else 720
    records = {r["metric"]: r for r in (full or initial)}
    note = (
        "These 7,200 datasets include the first 720 cases."
        if full
        else "This initial sample covers five of the fifty repetitions per configuration."
    )
    lines = [
        "",
        "### What changed over the final 31,933 updates?",
        "",
        f"I evaluated both checkpoints from the same run on the same {num(n)} datasets. {note} I subtract "
        "the value at 48,067 steps from the final value. A lower false discovery proportion is better. "
        "Higher values are better for the other four metrics.",
        "",
        "| Metric | 48,067 steps | 80,000 steps | Paired difference and 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for metric, title in titles.items():
        r = records[metric]
        a, b, d, lo, hi = (num(r[k], 4) for k in ("baseline_value", "value", "estimate", "lo", "hi"))
        lines.append(f"| {title} | {a} | {b} | {d} [{lo}, {hi}] |")
    lines.extend(
        [
            "",
            f"The [paired intervals](verification/panels/{source}.csv) use the same datasets in both "
            "columns for each resample. They describe the differences between these two sets of weights "
            "on the reconstructed simulations. Variation across training seeds remains unmeasured at this "
            "scale.",
        ]
    )
    return lines


def latest_prediction(table, records, base):
    """Keep the largest verified, balanced extension visible without recounting its prefix."""
    from scripts.support_prediction import REPEATS as SUPPORT
    from scripts.tab_prediction import REPEATS

    field, size, allowed = {
        "9": ("bma_tab", 144, REPEATS),
        "19": ("bma", 18, SUPPORT),
    }[table]
    sizes = {}
    for r in records:
        if r["model"] != "main-0" or r["step"] != "80000" or (table == "19" and r["group"] != "C-800"):
            continue
        n = int(r["cases"])
        if (
            n in sizes
            or int(r["replicates"]) not in allowed
            or n != size * int(r["replicates"])
            or not 0 < float(r[field]) < math.inf
            or n > int(base["expected"])
        ):
            raise ValueError("Check the prediction grid or the number of repeats")
        sizes[n] = float(r[field])
    n = int(base["available"])
    if n in sizes and not math.isclose(sizes[n], float(base["measured"]), rel_tol=1e-12):
        raise ValueError("The diagnostic and primary estimates disagree on identical cases")
    if not sizes or max(sizes) <= n:
        return base
    count = max(sizes)
    if count == int(base["expected"]):
        raise ValueError("Include a completed extension in the primary report")
    return dict(base, available=str(count), measured=str(sizes[count]))


def standard_findings(primary, jobs, standard, prediction_panels=None):
    """Keep the first page focused on measurements at the final checkpoint."""
    plan = [r for r in jobs if r["method"] == "main-0"]
    if not any(r["study"] == "main" and r["status"] == "complete" for r in plan):
        return []
    if len(plan) != 9 or any(r["observed_step"] != "80000" for r in plan):
        raise ValueError("Check the nine standard-model evaluations")
    total = sum(int(r["records"]) for r in plan)
    if sum(int(r["expected"]) for r in plan) != 50990 or total > 50990:
        raise ValueError("Unexpected size for the final model test sets")
    done = sum(r["status"] == "complete" for r in plan)
    complete = [r for r in standard if r["result_complete"]]
    same = [r for r in complete if r["matches_at_print_precision"]]
    tests = sum(r["metric"] in ("p", "holm") for r in same)
    estimates = {
        (r["table"], r["row"], r["metric"]): r
        for r in primary
        if r["statistic"] == "estimate" and r["kind"] == "performance"
    }
    results, extra = [], []
    for table, method, metric, title, digits in (
        ("1", "main-0", "auprc", "Ranking of active variables · AUPRC", 4),
        ("1", "main-0", "exact", "Exact recovery", 4),
        ("1", "main-0", "fdp", "False discovery proportion", 4),
        ("3", "main-0", "auprc", "Ranking among 20 variables · AUPRC", 4),
        ("6", "main-0", "t50_34", "50% detection threshold for the second interaction", 1),
        ("12", "main-0", "auprc", "OpenML with simulated responses · AUPRC", 4),
        ("13", "main-0", "tab_ratio", "OpenML with observed responses · RMSE / TabPFN", 4),
        ("8", "main-0", "ece", "Mean calibration error", 5),
        ("9", "main-0", "bma_tab", "Simulations · RMSE / TabPFN", 4),
        ("11", "main-0", "exact_C800", "Exact recovery on design C at 800 rows", 4),
        ("19", "C-800", "main-0_bma", "RMSE / noise on design C at 800 rows", 4),
    ):
        row = estimates[table, method, metric]
        if prediction_panels and table in prediction_panels:
            later = latest_prediction(table, prediction_panels[table], row)
            if later != row:
                extra.append(table)
                row = later
        n, expected = int(row["available"]), int(row["expected"])
        if not n:
            continue
        if not 0 < n <= expected or row["reduced"] != "False":
            raise ValueError("Invalid standard model comparison")
        full = n == expected
        if full != (row["status"] in ("match", "different")):
            raise ValueError("Inconsistent status of final comparison")
        val = row["measured"]
        point = val if val.startswith(("<", ">")) else num(val, digits)
        results.append(
            (
                not full,
                int(table),
                f"| {table} | {title} | {num(n)} / {num(expected)} | "
                f"{point} | {row['published']} | {'Complete' if full else 'Partial'} |",
            )
        )
    results.sort(key=lambda t: t[:2])
    supplement = []
    if extra:
        supplement = [
            "For "
            + ("Tables " if len(extra) > 1 else "Table ")
            + " and ".join(extra)
            + ", I use the largest verified paired samples. These extensions include the initial cases "
            "and remain separate from the main report total while coverage is incomplete.",
            "",
        ]
    return [
        "## Results for the model trained on Colab",
        "",
        "The standard model with seed 0 completed **80,000 updates**. This archive contains "
        f"**{num(total)} of 50,990 evaluations** and **{done} of 9 complete series**. Several tables "
        "reuse the same datasets. I describe the smaller runs on the Mac separately below.",
        "",
        "| Table | Metric | Cases included / planned | Final model | Paper | Coverage |",
        "|---:|---|---:|---:|---:|---|",
        *(text for _, _, text in results),
        "",
        "A higher AUPRC indicates a better ranking. An RMSE / TabPFN ratio below 1 favors SelectPFN. The "
        "“Cases included / planned” and “Coverage” columns refer to each metric, including the number of "
        "comparisons possible with TabPFN.",
        "",
        *supplement,
        f"Of the **{len(complete)} metrics** for the standard model computed at the required sample "
        f"sizes, **{len(same)}** agree at the published precision, including interval bounds. Of those "
        f"matches, **{tests}** are p-values. The [count by metric](verification/standard_scope.csv) "
        "includes results repeated across tables. Agreement after rounding does not establish that the "
        "datasets are identical.",
        "",
    ]


def main_report(rows, grid, primary):
    """Compare one model at the latest complete test grid with the five published triples."""
    titles = dict(
        auprc="Area under the precision–recall curve",
        auroc="Area under the ROC curve",
        tpr="Recall of active variables",
        fdp="False discovery proportion",
        exact="Exact recovery",
    )
    index = {
        (r["method"], r["metric"]): r
        for r in grid
        if r["group"] == "all" and (r["method"] == "main-0" or r["method"].startswith("paper-"))
    }
    data = {}
    for r in rows:
        step, metric = int(r["step"]), r["metric"]
        key = r["method"], metric
        lo, point, hi = (float(r[k]) for k in ("lo", "estimate", "hi"))
        if (
            key not in index
            or key in data
            or metric not in titles
            or r["method"] != ("main-0" if step == 4000 else f"paper-{step}")
            or r["final"] != str(step == 80000)
            or r["cases"] != "7200"
            or r["draws"] != "2000"
            or r["step"] != index[key]["step"]
            or index[key]["full_cases"] != "7200"
            or not math.isclose(point, float(index[key]["full"]), rel_tol=0, abs_tol=1e-12)
            or not 0 <= lo <= point <= hi <= 1
        ):
            raise ValueError(f"Inconsistent Table 1 estimate at {key}")
        data[key] = r
    latest = max(int(r["step"]) for r in rows)
    if (
        set(index) != set(data)
        or latest <= 4000
        or len(data) != len(titles) * len({r["step"] for r in rows})
    ):
        raise ValueError("Incomplete Table 1 checkpoint comparison")
    ref = {
        (r["metric"], r["statistic"]): r
        for r in primary
        if r["table"] == "1" and r["row"] == "main-0" and r["kind"] == "performance"
    }
    stage = "final" if latest == 80000 else "intermediate"
    lines = [
        "",
        f"### Table 1 · The {stage} model at {num(latest)} steps",
        "",
        "Each estimate for the 7,200 test datasets is followed by its 95% interval. I compute the "
        "difference by subtracting the published figure from my estimate. A lower false discovery "
        "proportion is better. Higher values are better for the other four metrics.",
        "",
        "| Metric | Colab model | Paper · 80,000 steps | Difference |",
        "|---|---:|---:|---:|",
    ]
    for metric, title in titles.items():
        value = data[f"paper-{latest}", metric]
        stats = ("estimate", "lo", "hi")
        observed, lo, hi = (num(value[s], 4) for s in stats)
        paper, a, b = (ref[metric, s]["published"] for s in stats)
        for s in stats:
            r = ref[metric, s]
            if r["coverage"] == "complete" and (
                latest != 80000
                or r["reduced"] != "False"
                or r["available"] != "7200"
                or float(r["measured"]) != float(value[s])
            ):
                raise ValueError(f"Different primary Table 1 result for {metric}/{s}")
        delta = float(value["estimate"]) - float(ref[metric, "estimate"]["published"])
        lines.append(f"| {title} | {observed} [{lo}, {hi}] | {paper} [{a}, {b}] | {num(delta, 4)} |")
    lines.extend(
        [
            "",
            "The [intervals by checkpoint](verification/panels/main_intervals.csv) come from 2,000 "
            "resamples of whole datasets with the model weights held fixed. They describe variation "
            "across test datasets. Measuring variation across training runs requires multiple seeds.",
        ]
    )
    return lines


def low_report(primary):
    """Table 3 at full training and test size, retaining the four reported designs."""
    titles = dict(auprc="AUPRC", tpr="Recall", fdp="False discovery proportion")
    selected = [
        r for r in primary if r["table"] == "3" and r["row"] == "main-0" and r["kind"] == "performance"
    ]
    if not any(r["coverage"] == "complete" and r["reduced"] == "False" for r in selected):
        return []
    entries = {(r["metric"], r["statistic"]): r for r in selected}
    expected = {(m, s) for m in titles for s in ("estimate", "lo", "hi")}
    expected.update((d, "estimate") for d in "ABCD")
    if set(entries) != expected or len(entries) != len(selected):
        raise ValueError("Incomplete or repeated Table 3 values")
    for (m, _), r in entries.items():
        n = 2400 if m in titles else 600
        if (
            r["coverage"] != "complete"
            or r["reduced"] != "False"
            or r["available"] != str(n)
            or r["expected"] != str(n)
            or not 0 <= float(r["measured"]) <= 1
            or not 0 <= float(r["published"]) <= 1
        ):
            raise ValueError("Inconsistent sample size or score for Table 3")
    lines = [
        "",
        "### Table 3 · Selection among 20 predictors",
        "",
        "I evaluated the standard model with seed 0 at 80,000 steps on all 2,400 reconstructed datasets. "
        "The 95% intervals capture variation across test datasets with the weights held fixed. The last "
        "column subtracts the published value from my estimate.",
        "",
        "| Metric | Colab model | Paper | Difference |",
        "|---|---:|---:|---:|",
    ]
    for m, label in titles.items():
        fields = [entries[m, key] for key in ("estimate", "lo", "hi")]
        a, b = [[float(item[key]) for item in fields] for key in ("measured", "published")]
        if any(not (x[1] <= x[0] <= x[2]) for x in (a, b)):
            raise ValueError("Invalid Table 3 interval")
        x, y = [[num(v, p) for v in group] for group, p in ((a, 4), (b, 3))]
        lines.append(
            f"| {label} | {x[0]} [{x[1]}, {x[2]}] | {y[0]} [{y[1]}, {y[2]}] | {num(a[0] - b[0], 4)} |"
        )
    a = [float(entries[d, "estimate"]["measured"]) for d in "ABCD"]
    b = [float(entries[d, "estimate"]["published"]) for d in "ABCD"]
    if (
        not math.isclose(
            statistics.mean(a), float(entries["auprc", "estimate"]["measured"]), rel_tol=0, abs_tol=1e-12
        )
        or abs(statistics.mean(b) - float(entries["auprc", "estimate"]["published"])) > 0.00100001
    ):
        raise ValueError("Design means do not reproduce the Table 3 average")
    lines.extend(["", "| Design | Datasets | My AUPRC | Paper | Difference |", "|---|---:|---:|---:|---:|"])
    for label, x, y in zip("ABCD", a, b, strict=True):
        lines.append(f"| {label} | 600 | {num(x, 4)} | {num(y, 3)} | {num(x - y, 4)} |")
    lines.extend(
        [
            "",
            "Each design accounts for a quarter of the result. Design D therefore contributes "
            f"{num((a[3] - b[3]) / 4, 4)} to the overall AUPRC difference, subject to rounding of the "
            "published values. This breakdown locates the difference but cannot establish its cause.",
        ]
    )
    return lines


def shap_extension(primary):
    """Report larger complete repeats without changing the paired first-repeat result."""
    data = {}
    for r in primary:
        if int(r["table"]) == 20 and r["row"] == "main-0-vs-tab_shap" and r["metric"] == "delta":
            if r["statistic"] in data:
                raise ValueError("Repeated SHAP comparison")
            data[r["statistic"]] = r
    if not data:
        return []
    counts = {(int(row["available"]), int(row["expected"])) for row in data.values()}
    if len(counts) != 1 or set(data) != {"estimate", "lo", "hi"}:
        raise ValueError("Incomplete SHAP interval")
    n, target = next(iter(counts))
    if target != 960 or n < 48 or n > target or n % 48:
        raise ValueError("Expected balanced 48-setting SHAP replicates")
    if n == 48:
        return []
    estimate, lo, hi = [float(data[k]["measured"]) for k in ("estimate", "lo", "hi")]
    if not (-1 <= estimate <= 1 and -1 <= lo <= hi <= 1):
        raise ValueError("Check SHAP difference or bounds")
    published = num(data["estimate"]["published"], 3)
    return [
        "",
        "#### Table 20 · Additional repetitions with SHAP",
        "",
        f"On the **{num(n)} of 960 datasets** available, the mean AUPRC difference between the model at "
        f"80,000 steps and TabPFN with SHAP is **{num(estimate, 4)}** [{num(lo, 4)}, {num(hi, 4)}]. Table "
        f"20 reports {published}. The {n // 48} repetitions of 48 configurations include the previous 48 "
        "datasets. The [measurements for Tables 3 and 20](report/comparison.csv) use all eight TabPFN "
        "estimators and the same simulations for both methods.",
    ]


def importance_comparisons(rows, primary, budget):
    """Keep first-replicate comparisons outside the full Wilcoxon families."""
    from scripts.importance_pairs import summaries

    labels = {"tab_perm": "Permutation", "tab_shap": "SHAP"}
    lines = [
        "",
        "### Tables 15 and 20 · How does SelectPFN compare with TabPFN on the first repetition?",
        "",
        "Here TabPFN ranks the variables. I compare selection AUPRC on the same datasets at 4,000 and "
        "80,000 steps. A positive difference favors SelectPFN. Each row covers one repetition of every "
        "configuration. The two rows for each method use the same datasets.",
        "",
        "| Method | Steps | Datasets / planned | SelectPFN AUPRC | TabPFN AUPRC | Difference and 95% CI | "
        "Paper difference | Wins / ties / losses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, published in summaries(rows, primary, budget):
        x, y, d, lo, hi = [num(r[k], 4) for k in ("selectpfn", "tabpfn", "estimate", "lo", "hi")]
        lines.append(
            f"| {labels[r['method']]} | {num(r['step'])} | {num(r['cases'])} / {num(r['target'])} | {x} | "
            f"{y} | {d} [{lo}, {hi}] | {num(published, 3)} | {r['wins']} / {r['ties']} / {r['losses']} |"
        )
    return (
        lines
        + [
            "",
            "The permutation test uses **one of eight TabPFN estimators** on 144 of 1,440 datasets. SHAP uses "
            "all eight on 48 of 960 datasets. The intervals come from 2,000 resamples of paired scores. The "
            "[results by design](verification/panels/importance_pairs.csv) remain exploratory. The "
            "full-sample tests and Holm corrections for both tables remain incomplete.",
        ]
        + shap_extension(primary)
    )


def permutation_comparisons(rows):
    """Keep the per-width eight-component trials separate from the complete Table 15 family."""
    data = {(r["features"], r["contrast"]): r for r in rows}
    widths = {r["features"] for r in rows}
    known = {"50", "200", "500"}
    expected = {(p, kind) for p in widths for kind in ("standard_minus_eight", "eight_minus_one")}
    if (
        not rows
        or widths - (known | {"all"})
        or ("all" in widths) != (known <= widths)
        or set(data) != expected
        or len(data) != len(rows)
        or len({r["sha256"] for r in rows}) != 1
    ):
        raise ValueError("Missing or repeated permutation comparisons")
    lines = [
        "",
        "#### Table 15 · Effect of the number of TabPFN estimators",
        "",
        "Each row covers the first repetition of the 48 configurations at a fixed number of predictors. "
        "Both versions of TabPFN use the same datasets and permutation seeds. I report paired AUPRC "
        "differences with 95% intervals. The paper pools three predictor counts over ten repetitions, for "
        "a total of 1,440 datasets.",
        "",
        "| Predictors | Datasets | Standard at 80,000 steps | TabPFN with 1 | TabPFN with 8 | Standard "
        "minus TabPFN with 8 | TabPFN with 8 minus TabPFN with 1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in ("50", "200", "500", "all"):
        if p not in widths:
            continue
        n = 144 if p == "all" else 48
        a = data[p, "standard_minus_eight"]
        keys = ("standard", "single", "ensemble")
        x, y, z = (float(a[k]) for k in keys)
        cells = ["All" if p == "all" else p, str(n), num(x, 4), num(y, 4), num(z, 4)]
        for r, diff in ((a, x - z), (data[p, "eight_minus_one"], z - y)):
            lo, d, hi = (float(r[k]) for k in ("lo", "estimate", "hi"))
            counts = [int(r[k]) for k in ("wins", "ties", "losses")]
            if (
                min(counts) < 0
                or sum(counts) != n
                or int(r["cases"]) != n
                or not all(0 <= float(r[k]) <= 1 and float(r[k]) == float(a[k]) for k in keys)
                or not -1 <= lo <= d <= hi <= 1
                or not math.isclose(diff, d, abs_tol=1e-12)
            ):
                raise ValueError("Inconsistent permutation statistics")
            cells.append(f"{num(d, 4)} [{num(lo, 4)}, {num(hi, 4)}]")
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [
        "",
        "This [eight-estimator check](verification/panels/permutation_ensemble.csv) covers only part of "
        "the sample. I exclude it from the Holm correction in Table 15.",
    ]


def standard_comparisons(rows, primary, studies=("main", "low")):
    """Include only the final network paired with full 50-replicate controls."""
    from scripts.standard_pairs import MODEL, STUDIES, N, methods

    labels = {
        "bart": "BART",
        "dart": "DART",
        "lasso": "Lasso",
        "enet": "Elastic Net",
        "scad": "SCAD",
        "mcp": "MCP",
        "dc": "DC-SIS",
        "hsic": "HSIC-Lasso",
        "gpard": "GP-ARD",
        "group": "Group-MCP",
        "lassonet": "LassoNet",
        "sparse": "Sparse Bayesian network",
        "linear": "LinearPFN",
    }
    ref = {
        (int(r["table"]), r["row"], r["metric"], r["statistic"]): r
        for r in primary
        if r["coverage"] == "complete" and r["reduced"] == "False"
    }
    planned = {(s, m) for s in studies for m in methods(s)}
    by_name = {(r["study"], r["reference"]): r for r in rows}
    if set(by_name) != planned or len(rows) != len(planned):
        raise ValueError("Missing or repeated matched comparison")
    lines = [
        "",
        "### On how many datasets does the standard model rank active variables better?",
        "",
        "Each row compares the standard model with seed 0 against another method on the same datasets. A "
        "win requires a strictly higher AUPRC. I count ties separately. The mean difference also captures "
        "the size of each gain or loss. The 95% intervals come from 2,000 resamples of whole pairs.",
    ]
    for study in studies:
        t, n = STUDIES[study], N[study]
        lines += [
            "",
            f"**Table {t} · {num(n)} datasets per method**",
            "",
            "| Method | Wins | Ties | Losses | Mean difference and interval | Published difference |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in methods(study):
            r = by_name[study, m]
            row = f"{MODEL}-vs-{m}"
            wins, ties, losses = [int(r[k]) for k in ("wins", "ties", "losses")]
            if (
                int(r["table"]) != t
                or int(r["step"]) != 80000
                or int(r["cases"]) != n
                or wins + ties + losses != n
                or min(wins, ties, losses) < 0
                or not math.isclose(
                    float(r["standard_mean"]) - float(r["reference_mean"]),
                    float(r["estimate"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(f"Different samples or means for {t}/{m}")
            for key, stat, source in (
                ("delta", "estimate", "estimate"),
                ("delta", "lo", "lo"),
                ("delta", "hi", "hi"),
                ("count", "estimate", "cases"),
                ("p", "estimate", "wilcoxon_p"),
            ):
                item = ref.get((t, row, key, stat))
                if (
                    not item
                    or int(item["available"]) != n
                    or int(item["expected"]) != n
                    or float(item["measured"]) != float(r[source])
                ):
                    raise ValueError(f"Paired scores disagree with the primary report at {t}/{m}/{source}")
            published = ref[t, row, "delta", "estimate"]["published"]
            delta, lo, hi = (num(r[key], 4) for key in ("estimate", "lo", "hi"))
            lines.append(
                f"| {labels[m]} | {num(wins)} | {num(ties)} | {num(losses)} | {delta} [{lo}, {hi}] | {published} |"
            )
    lines += [
        "",
        "The [differences by method](verification/panels/standard_pairs.csv) include the two-sided "
        "Wilcoxon p-value and its base-ten logarithm, which remains readable when the p-value is too "
        "small to represent directly. Holm corrections require the full family. Comparisons with TabPFN "
        "have their own sample sizes, and the large network requires a separate training run. "
        "Implementation choices may affect the differences, particularly for Group-MCP and the sparse "
        "Bayesian network.",
    ]
    return lines


def design_progress(rows, grid):
    """Relate a signed total change to D without attributing it to a particular cause."""
    from scripts.design_contributions import checkpoint_designs

    rebuilt = checkpoint_designs(grid)
    if not rebuilt or rows != [{k: str(v) for k, v in r.items()} for r in rebuilt]:
        raise ValueError("Inconsistent decomposition of the main grid")
    values = {(r["step"], r["designs"]): r for r in rebuilt}
    steps = sorted({r["step"] for r in rebuilt})
    k = steps[-1]
    abc, d, all_four = (values[k, g] for g in ("ABC", "D", "ABCD"))
    lines = [
        "",
        "### How much of the AUPRC difference comes from design D?",
        "",
        "Each of the four designs contributes a quarter of the mean. The A, B and C column pools the "
        "5,400 cases from the first three designs. D covers 1,800 cases. Its contribution is a quarter of "
        "the difference from the value for D in Figure 1 of the paper. I add the contributions with their "
        "signs.",
        "",
        "| Steps | A, B and C | D | Overall | Overall difference | Contribution of D |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| Figure 1 ≈ | {num(abc['figure_mean'], 4)} | {num(d['figure_mean'], 4)} "
        f"| {num(all_four['figure_mean'], 4)} | — | — |",
    ]
    for step in steps:
        part, fourth, total = (values[step, g] for g in ("ABC", "D", "ABCD"))
        lines.append(
            f"| {num(step)} | {num(part['measured'], 4)} | {num(fourth['measured'], 4)} | "
            f"{num(total['measured'], 4)} | {num(total['contribution_figure'], 4)} | "
            f"{num(fourth['contribution_figure'], 4)} |"
        )
    lines.extend(
        [
            "",
            "The figure gives approximate values. Allowing for rounding in the tables, the contribution "
            f"of D at {num(k)} steps lies between {num(d['contribution_min'], 4)} and "
            f"{num(d['contribution_max'], 4)}. These [rounding "
            "bounds](verification/panels/main_designs.csv) describe the precision of the published "
            "numbers. They do not measure statistical variation.",
            "",
            "The fixed weights of the network that generates responses for D are unknown. This breakdown "
            "locates the differences but cannot establish their cause. The main result includes all four "
            "designs.",
        ]
    )
    return lines


def response_networks(summary, by_seed):
    """Keep distinct the generator's fixed weights, the test cases and the learned model."""
    from scripts.draw_panel import STEPS

    sizes = {"main": 72, "low": 24, "known": 28}
    labels = {"main": "Main", "low": "20 variables", "known": "Real predictors"}
    values = {}
    for r in by_seed:
        step, study, seed = int(r["step"]), r["study"], int(r["seed"])
        part = values.setdefault((step, study), {})
        v = float(r["auprc"])
        if (
            step not in STEPS
            or study not in sizes
            or int(r["cases"]) != sizes[study]
            or seed in part
            or seed not in range(65)
            or not 0 <= v <= 1
        ):
            raise ValueError("Invalid design D weight comparison")
        part[seed] = v
    expected = {(step, s) for step, _ in values for s in sizes}
    if not values or set(values) != expected or len(summary) != len(expected):
        raise ValueError("Incomplete design D weight panel")
    lines = [
        "",
        "### How sensitive is design D to the choice of weights?",
        "",
        "This check uses two repetitions of each configuration of D. Each response generator uses the "
        "same weights across all datasets. At each checkpoint, I hold the predictors, active indices, "
        "standardized noise, signal-to-noise ratio and SelectPFN model fixed. Only the generator network "
        "changes.",
        "",
        "| Steps | Study | Datasets | Original AUPRC | Mean of 64 other draws | Draws above the original |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        step, study = int(r["step"]), r["study"]
        part = values.pop((step, study), {})
        if set(part) != set(range(65)):
            raise ValueError("Expected the original and 64 other weight draws")
        a = [part[i] for i in range(1, 65)]
        avg = statistics.mean(a)
        above = sum(v > part[0] for v in a)
        if (
            int(r["cases"]) != sizes[study]
            or int(r["alternatives"]) != 64
            or float(r["original"]) != part[0]
            or int(r["higher"]) != above
            or not math.isclose(float(r["mean"]), avg, abs_tol=1e-12)
        ):
            raise ValueError("Inconsistent design D seed summary")
        lines.append(
            f"| {num(step)} | {labels[study]} | {sizes[study]} | {num(part[0], 4)} "
            f"| {num(avg, 4)} | {above} / 64 |"
        )
    lines.extend(
        [
            "",
            "The [results by draw](verification/panels/design_D_by_weight.csv) and their "
            "[spread](verification/panels/design_D_sensitivity.csv) measure sensitivity to this choice. I "
            "keep the original draw with seed 0 for all main comparisons. None of these draws identifies "
            "the author’s weights.",
        ]
    )
    return lines


def response_change(rows, by_seed):
    """Keep A, B and C fixed while comparing all predeclared generators of D."""
    names = {"main": "Main", "low": "20 variables", "known": "Real predictors"}
    sizes = {"main": 288, "low": 96, "known": 112}
    original = {(int(r["step"]), r["study"], int(r["seed"])): float(r["auprc"]) for r in by_seed}
    if len(original) != 390 or len(by_seed) != len(original):
        raise ValueError("Both original response studies are required")
    points = {k: {} for k in names}
    fixed = {}
    for r in rows:
        study, seed = r["study"], int(r["seed"])
        if (
            study not in names
            or seed not in range(65)
            or seed in points[study]
            or int(r["cases"]) != sizes[study]
            or (int(r["baseline"]), int(r["step"])) != (36662, 80000)
        ):
            raise ValueError("Unexpected response comparison")
        for key in ("d", "all"):
            a, b, d = (float(r[f"{key}_{field}"]) for field in ("before", "after", "change"))
            if not (0 <= a <= 1 and 0 <= b <= 1 and math.isclose(b - a, d, abs_tol=1e-12, rel_tol=0)):
                raise ValueError("Inconsistent paired gain")
        for k, field in ((36662, "before"), (80000, "after")):
            d, total = float(r[f"d_{field}"]), float(r[f"all_{field}"])
            abc = (4 * total - d) / 3
            if (
                original.get((k, study, seed)) != d
                or not -1e-12 <= abc <= 1 + 1e-12
                or not math.isclose(fixed.setdefault((k, study), abc), abc, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError("The fixed designs or D averages changed")
        points[study][seed] = r
    lines = [
        "",
        "### Does the model’s improvement depend on the generator for D?",
        "",
        "The four designs A, B, C and D carry equal weight in each of the first two repetitions of every "
        "configuration. I keep the responses for A, B and C and replace the generator for D. I use the "
        "same draw at both checkpoints. The last column counts alternative draws for which overall AUPRC "
        "increases between checkpoints.",
        "",
        "| Study | Datasets per draw | 80,000 steps, original draw | 80,000 steps, mean of 64 other draws "
        "| Mean gain since 36,662, other draws | Draws with a gain |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for study, label in names.items():
        drawn = points[study]
        if set(drawn) != set(range(65)):
            raise ValueError("Missing paired response network")
        initial = float(drawn[0]["all_after"])
        alt = [float(drawn[i]["all_after"]) for i in range(1, 65)]
        delta = [float(drawn[i]["all_change"]) for i in range(1, 65)]
        lines.append(
            f"| {label} | {sizes[study]} | {num(initial, 4)} | {num(statistics.mean(alt), 4)} | "
            f"{num(statistics.mean(delta), 4)} | {sum(d > 0 for d in delta)} / 64 |"
        )
    lines.extend(
        [
            "",
            "These [comparisons by draw](verification/panels/design_D_paired.csv) share the same data. "
            "Their mean measures sensitivity to the generator on this subset. The Table 1 result retains "
            "its 7,200 datasets and original generator.",
        ]
    )
    return lines


def recovery_draws(rows):
    """Keep the repeated responses distinct from independent feature samples."""
    data = {(int(r["n"]), int(r["seed"])): r for r in rows}
    sizes = (100, 300, 800) if any(n == 800 for n, _ in data) else (100, 300)
    if len(rows) != 65 * len(sizes) or set(data) != {(n, i) for n in sizes for i in range(65)}:
        raise ValueError("Incomplete design D sensitivity grid")
    lines = [
        "",
        "#### Design D · Effect of the response generator",
        "",
        "The paper does not provide the network weights used to simulate responses for design D. I held "
        "the model at 80,000 steps, the predictors, the active variables and the standardized noise "
        "fixed. Only the response generator changed. Each draw applies to the same 36 datasets per sample "
        "size from the first two repetitions.",
        "",
        "| Rows | Exact recoveries with the original draw | Original rate | Mean of the 64 other rates | "
        "Range of other rates |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n in sizes:
        counts = []
        for i in range(65):
            r = data[n, i]
            count = int(r["exact"])
            if (
                int(r["cases"]) != 36
                or not 0 <= count <= 36
                or not math.isclose(float(r["rate"]), count / 36, abs_tol=1e-14, rel_tol=0)
            ):
                raise ValueError("Inconsistent design D exact support rate")
            counts.append(count)
        first, *others = counts
        lines.append(
            f"| {n} | {first} / 36 | {num(first / 36, 4)} | {num(statistics.mean(others) / 36, 4)} | "
            f"{num(min(others) / 36, 4)} to {num(max(others) / 36, 4)} |"
        )
    lines.extend(
        [
            "",
            "The [65 draws](verification/panels/design_D_recovery.csv) reuse the same datasets. The "
            "spread measures sensitivity to this choice. The main result on 540 datasets per sample size "
            "retains the original draw. "
            + (
                "I evaluated the 36 datasets with 800 rows separately using the same 65 generators."
                if 800 in sizes
                else "This check excludes datasets with 800 rows."
            ),
        ]
    )
    return lines


def recovery_final(rows, primary):
    """Reconcile the exact counts with every direct entry in Tables 4, 11 and 18."""
    data = {r["group"]: r for r in rows}
    expected = {f"{d}-{n}" for d in ("A", "B", "C", "D", "L", "L10") for n in (100, 300, 800)}
    if len(rows) != 19 or set(data) != expected | {"all"}:
        raise ValueError("Unexpected groups in the full support comparison")
    points = {
        (r["table"], r["row"], r["metric"]): r
        for r in primary
        if r["statistic"] == "estimate" and r["table"] in ("4", "11", "18")
    }

    def check(key, value):
        row = points[key]
        if (
            row["available"] != "540"
            or row["expected"] != "540"
            or not math.isclose(float(row["measured"]), value, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Support summary disagrees with the primary report")

    for group in expected:
        r = data[group]
        design, n = group.split("-")
        if int(r["cases"]) != 540 or int(r["exact"]) - int(r["adapted_exact"]) != int(r["gained"]) - int(
            r["lost"]
        ):
            raise ValueError("Inconsistent exact support counts")
        for metric in ("exact", "fnr", "fpr"):
            value = int(r["exact"]) / 540 if metric == "exact" else float(r[metric])
            check(("18", group, "main-0_" + metric), value)
            if design in ("C", "D", "L10") and n != "100" and metric != "fpr":
                check(("4", group, "main-0_" + metric), value)
    all_cases, c = data["all"], data["C-800"]
    check(("11", "main-0", "exact_C800"), int(c["exact"]) / 540)
    fields = ("cases", "exact", "gained", "lost", "adapted_exact", "tied_cases", "inclusive_exact")
    if (
        any(int(all_cases[k]) != sum(int(data[g][k]) for g in expected) for k in fields)
        or sum(int(c[k]) for k in ("both", "one", "neither")) != 540
        or int(c["exact"]) > int(c["both"])
        or not math.isclose(
            (int(all_cases["gained"]) - int(all_cases["lost"])) / 9720,
            float(all_cases["difference"]),
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Inconsistent totals for the support grid")
    return [
        "",
        "### How do the models differ on the same 9,720 datasets?",
        "",
        "At 80,000 updates, the standard model recovers the exact set of active variables in "
        f"**{num(all_cases['exact'])} of 9,720 cases**, compared with {num(all_cases['adapted_exact'])} "
        "for the reduced model with seed 0 at 4,000 updates. Only the former succeeds in "
        f"{num(all_cases['gained'])} cases and only the latter in {num(all_cases['lost'])}. The "
        f"difference is {num(100 * float(all_cases['difference']), 2)} percentage points [95% interval "
        f"from {num(100 * float(all_cases['lo']), 2)} to {num(100 * float(all_cases['hi']), 2)}]. "
        "Training duration and batch size change together.",
        "",
        "On the 540 datasets for C with 800 rows, the standard model finds the interaction pair in "
        f"{num(c['both'])} cases. It recovers all six active variables with no errors in "
        f"**{num(c['exact'])} cases**, a rate of {num(int(c['exact']) / 540, 4)}. The paper reports 0.244 "
        "for seed 0 in Table 11. The [18 groups in Tables 4 and "
        "18](verification/panels/standard_support.csv) detail missed variables, false selections and the "
        "effect of probabilities equal to 0.5.",
    ]


def recovery_progress(rows, values):
    """Keep the repeated set decisions distinct from detection of the interaction alone."""
    data = {}
    measures = {"exact", "fnr", "fpr"}
    for r in rows:
        if r["study"] != "support" or r["group"] != "C-800" or r["metric"] not in measures:
            continue
        step, key, v = int(r["step"]), r["metric"], float(r["estimate"])
        part = data.setdefault(step, {})
        if int(r["cases"]) != 90 or key in part or not 0 <= v <= 1 or r["statistic"] != "mean":
            raise ValueError(f"Invalid Table 11 C-800 estimate at {step}/{key}")
        if key == "exact" and not math.isclose(90 * v, round(90 * v), rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Noninteger Table 11 C-800 count at {step}")
        part[key] = v
    if not data:
        return []
    ref = values["11", "main-0", "exact_C800"]
    if (
        4000 not in data
        or any(set(part) != measures for part in data.values())
        or ref["available"] != "90"
        or ref["expected"] != "540"
        or not math.isclose(float(ref["measured"]), data[4000]["exact"], abs_tol=1e-12)
    ):
        raise ValueError("Incomplete Table 11 C-800 panel or inconsistent reference")
    lines = [
        "",
        "### Does the model recover all six active variables on design C at 800 rows?",
        "",
        "Recovery is exact when all six active variables have probabilities above 0.5 and no other "
        "variable exceeds that threshold. I used the [same 90 "
        "datasets](verification/panels/checkpoint_estimates.csv) at every checkpoint, with five "
        "repetitions for each of the 18 configurations. The last two columns give the mean fraction of "
        "active variables missed and the mean fraction of inactive variables selected.",
        "",
        "| Run | Steps | Exact recoveries | Exact recovery rate | Miss rate | False positive rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for step, part in sorted(data.items()):
        title = "Reduced" if step == 4000 else "Main"
        lines.append(
            f"| {title} | {num(step)} | {round(90 * part['exact'])} / 90 | {num(part['exact'], 4)} "
            f"| {num(part['fnr'], 4)} | {num(part['fpr'], 5)} |"
        )
    lines.extend(
        [
            "",
            f"For seed 0, Table 11 reports {ref['published']} on 540 datasets after "
            "80,000 steps. The [paired differences](verification/panels/checkpoint_pairs.csv) cover the "
            "90 datasets shared across my evaluations. Multiple checkpoints from the same run represent a "
            "single seed.",
        ]
    )
    return lines


def interaction_progress(rows):
    """Keep the repeated checkpoint comparison distinct from the different trained priors."""
    data = {}
    settings = ["n=800,snr=5", "n=1000,snr=20"]
    for r in rows:
        if r["study"] != "sweep" or r["metric"] != "hit34" or r["group"] not in settings:
            continue
        step, key = int(r["step"]), r["group"]
        counts = data.setdefault(step, {})
        hits = 2 * int(r["cases"]) * float(r["estimate"])
        if (
            int(r["cases"]) != 20
            or key in counts
            or not 0 <= hits <= 40
            or not math.isclose(hits, round(hits), abs_tol=1e-10)
        ):
            raise ValueError(f"Invalid paired detection count at {step}/{key}")
        counts[key] = round(hits)
    if not data:
        return []
    if 4000 not in data or any(set(counts) != set(settings) for counts in data.values()):
        raise ValueError("Both interaction settings and the adapted reference are required")
    lines = [
        "",
        "### When does the standard model detect interactions?",
        "",
        "Each column uses the same 20 datasets at every checkpoint. For each dataset, I count how many of "
        "the two variables in the sinusoidal term have inclusion probabilities above 0.5. The denominator "
        "of 40 represents 20 pairs. I keep both decisions together when computing the [intervals for "
        "differences](verification/panels/checkpoint_pairs.csv).",
        "",
        "| Run | Steps | 800 rows, SNR 5 | 1,000 rows, SNR 20 |",
        "|---|---:|---:|---:|",
    ]
    for step, counts in sorted(data.items()):
        title = "Reduced" if step == 4000 else "Main"
        lines.append(f"| {title} | {num(step)} | {counts[settings[0]]} / 40 | {counts[settings[1]]} / 40 |")
    lines.extend(
        [
            "",
            "The first row comes from a separate run. The other rows follow successive checkpoints of the "
            "same network. The paper uses 100 datasets per configuration.",
        ]
    )
    return lines


def final_sweep(cells, primary):
    """Keep the original-sized seed-zero row separate from the omega-specific networks."""
    from scripts.standard_sweep import threshold

    ref = {
        (r["metric"], r["statistic"]): r
        for r in primary
        if r["table"] == "6"
        and r["row"] == "main-0"
        and r["coverage"] == "complete"
        and r["reduced"] == "False"
    }
    if len(cells) != 60 or len(ref) != 7:
        raise ValueError("Check all 30 settings and the complete standard row in Table 6")
    for pair in ("12", "34"):
        estimates = threshold(cells, pair)
        for field, value in zip(("estimate", "lo", "hi"), estimates, strict=True):
            entry = ref.get(("t50_" + pair, field))
            if entry is None and value is None:
                continue
            if not entry or int(entry["available"]) != 3000 or value is None:
                raise ValueError("Inconsistent threshold coverage")
            measured = entry["measured"]
            if not (
                measured == str(value)
                or (
                    not isinstance(value, str)
                    and math.isclose(float(measured), value, rel_tol=0, abs_tol=1e-10)
                )
            ):
                raise ValueError("Inconsistent threshold estimate")
    lines = [
        "",
        "### Table 6 · Interaction detection by the standard model at 80,000 steps",
        "",
        "This row covers 3,000 reconstructed datasets, with 100 repetitions of each of the 30 "
        "configurations. The total includes the first 20 repetitions per configuration. Here I examine x₃ "
        "and x₄ in the sinusoidal term. The table distinguishes the number of datasets where the model "
        "selects both variables from the fraction of individual detections out of 200 possible.",
        "",
        "| Rows | SNR | Neither | One only | Both | Detections | Rate | Paper |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, snr in ((800, 5), (1000, 20)):
        (r,) = [v for v in cells if int(v["n"]) == n and int(v["snr"]) == snr and str(v["pair"]) == "34"]
        row = ref[f"det_{n}", "estimate"]
        if int(row["available"]) != 100 or not math.isclose(
            float(r["proportion"]), float(row["measured"]), abs_tol=1e-14
        ):
            raise ValueError("Different headline detection rate")
        lines.append(
            f"| {num(n)} | {snr} | {r['neither']} | {r['one']} | {r['both']} | "
            f"{r['detected']} / 200 | {num(r['proportion'], 3)} | {row['published']} |"
        )
    a = ref["auprc", "estimate"]
    if int(a["available"]) != 3000:
        raise ValueError("Incomplete Table 6 AUPRC")
    observed, published = [
        [ref["t50_34", key][column] for key in ("estimate", "lo", "hi")]
        for column in ("measured", "published")
    ]
    t, lo, hi = [num(x, 1) for x in observed]
    product = ref["t50_12", "estimate"]
    lines += [
        "",
        f"Mean AUPRC is **{num(a['measured'], 4)}** here and {num(a['published'], 3)} in the paper. The "
        f"information threshold at which the fitted detection probability reaches 50% is **{t}** [{lo}, "
        f"{hi}], compared with {published[0]} [{published[1]}, {published[2]}]. Each resample keeps both "
        "variables from a dataset together. For the product x₁x₂, the thresholds are "
        f"`{product['measured']}` in my calculations and `{product['published']}` in the paper.",
        "",
        "The [counts by configuration](verification/panels/standard_sweep.csv) let readers reconstruct "
        "each rate. Changing the interaction weight ω requires separate training runs.",
    ]
    return lines


def interaction_check(rows, scores, names, n, where, steps=2000):
    """Reconcile both detection columns with direct counts for the permuted predictors."""
    from scripts.omega_summary import interaction_totals

    total_hits, maximum = interaction_totals(rows, scores, names, n, steps)
    diagnostic = (
        "Neither interaction variable exceeds the threshold for any model tested. The largest observed "
        f"probability for these two variables is {num(maximum, 4)}. "
        if not total_hits
        else ""
    )
    return [
        "",
        f"Each model uses the same {num(2 * n)} datasets across two settings from Table 6, one "
        "with 800 rows and a signal-to-noise ratio of 5, the other with 1,000 rows and a ratio of 20. "
        f"{diagnostic}The [counts by configuration]({where}/omega_conditions.csv) show how many datasets "
        "lead to zero, one or two selected variables after column permutation.",
    ]


def compact_thresholds(names, results):
    if not results:
        return []

    def format_point(value, precision):
        if value == "not reached":
            return value
        if isinstance(value, str) and value.startswith("<"):
            return "&lt; " + value[1:]
        return num(value, precision)

    if (names[0], 40000, "34") not in results:
        lines = [
            "",
            "#### Detection thresholds at 2,000 steps",
            "",
            "Each threshold gives the amount of information needed for the fitted curve to reach 50% "
            "detection. A lower threshold means easier detection. “Not reached” places the threshold "
            "above the tested range. The “&lt;” sign places it below.",
            "",
            "| Weight | Seed | x₁, x₂ | Paper | x₃, x₄ | Paper |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for name in names:
            row = [f"{int(name[6:8])}%", name[-1]]
            for pair in ("12", "34"):
                row.extend(
                    [
                        format_point(results[name, 2000, pair][0], 1),
                        format_point(results[name, "paper", pair], 0),
                    ]
                )
            lines.append("| " + " | ".join(row) + " |")
        return lines + [
            "",
            "The [breakdown of the 30 configurations](extended/omega_sweep_counts.csv) lets readers "
            "reconstruct these thresholds by counting both decisions for a dataset together.",
        ]

    lines = [
        "",
        "#### How much information is needed to detect the interactions?",
        "",
        "The threshold is the information level at which the fitted curve reaches 50% detection. A lower "
        "threshold means easier detection. I compare both training durations for the product of x₁ and x₂ "
        "and for the sinusoidal term involving x₃ and x₄.",
        "",
        "| Weight | Seed | Pair | 2,000 steps | 40,000 steps and 95% CI | Paper |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for name in names:
        for pair, label in [("12", "x₁, x₂"), ("34", "x₃, x₄")]:
            before = format_point(results[name, 2000, pair][0], 1)
            point, lo, hi = results[name, 40000, pair]
            after = format_point(point, 1)
            if lo is not None and hi is not None:
                after += f" [{num(lo, 1)}, {num(hi, 1)}]"
            paper = format_point(results[name, "paper", pair], 0)
            lines.append(f"| {int(name[6:8])}% | {name[-1]} | {label} | {before} | {after} | {paper} |")
    return lines + [
        "",
        "“Not reached” means the threshold exceeds the tested range. The “&lt;” sign places it below the "
        "grid. The counts at [2,000 steps](extended/omega_sweep_counts.csv) and [40,000 "
        "steps](omega-compact/omega_sweep_counts.csv) distinguish zero, one or two variables detected in "
        "each pair. The intervals use 2,000 resamples of whole datasets to keep both decisions together.",
    ]


def compact_effects(rows):
    """Distinguish changes of prior weight from changes of seed, at fixed duration."""
    if not rows:
        return []
    labels = {"auprc": "AUPRC", "det_800": "Detection (800, 5)", "det_1000": "Detection (1,000, 20)"}
    lines = [
        "",
        "#### Observed effects on the same datasets at 40,000 steps",
        "",
        "Each row subtracts the first measurement from the second. For seed 0, I start at a weight of 0%. "
        "When the seed changes, the weight stays fixed. The last column counts datasets where the second "
        "measurement is higher, equal or lower.",
        "",
        "| Change | Same hardware and precision | Metric | Difference and 95% CI | Paper difference | Higher / equal / lower |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        name, metric = r["model"], r["metric"]
        weight = int(name[6:8])
        change = f"0 → {weight}%" if name[-1] == "0" else f"Seed 0 → 1 at {weight}%"
        hardware = "Yes" if r["same_hardware"] else "Unconfirmed"
        delta = f"{num(r['estimate'], 4)} [{num(r['lo'], 4)}, {num(r['hi'], 4)}]"
        counts = " / ".join(num(r[k]) for k in ("higher", "equal", "lower"))
        lines.append(
            f"| {change} | {hardware} | {labels[metric]} | {delta} | {num(r['article'], 3)} | {counts} |"
        )
    return lines + [
        "",
        "The [paired differences](omega-compact/omega_contrasts.csv) cover 3,000 datasets for AUPRC and "
        "100 per condition for detection. Each dataset retains both decisions for x₃ and x₄. Individual "
        "intervals use 2,000 resamples with the networks held fixed and no correction for multiple "
        "comparisons. They do not measure variation across training runs. A change of hardware could also "
        "contribute to the difference. The reference differences use the rounded values in Table 6.",
    ]


def comparison_compact(out, manifest):
    """Keep long small-batch trials independent of the nine short Table 6 fits."""
    from scripts.omega_summary import LONG, METRICS, duration_result, paired_results, threshold_results

    results = duration_result(out, manifest)
    if results is None:
        return []
    names, pairs, scores, conditions = results
    lines = [
        "",
        "### Table 6 · What changes after 40,000 steps with small batches?",
        "",
        f"I have complete comparisons for **{len(names)} of 9 variants**. Each row uses the same 3,000 "
        "test datasets at 2,000 and 40,000 steps. I trained the two networks separately with the same "
        "target of 16,000 cells. The detection columns refer to x₃ and x₄ at the indicated sample sizes "
        "and signal-to-noise ratios.",
        "",
        "| Weight | Seed | Training at 40,000 | AUPRC at 2,000 | AUPRC at 40,000 | Paper | Change and 95% "
        "CI | Detection at 40,000 / paper (800, 5) | Detection at 40,000 / paper (1,000, 20) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        hardware = {pairs[name, metric].get("training_40000", "") for metric in METRICS}
        if len(hardware) != 1:
            raise ValueError("Inconsistent training hardware for a Table 6 network")
        cells = [f"{int(name[6:8])}%", name[-1], hardware.pop() or "—"]
        for metric in METRICS:
            trial = pairs[name, metric]
            row = scores["6", name, metric]
            a, b = float(trial["initial"]), float(trial["extended"])
            published = row["published"]
            if metric == "auprc":
                delta = f"{num(b - a, 4)} [{num(trial['lo'], 4)}, {num(trial['hi'], 4)}]"
                cells.extend([num(a, 4), num(b, 4), published, delta])
            else:
                cells.append(f"{num(b, 3)} / {published}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(interaction_check(conditions, scores, names, 100, LONG, 40000))
    lines.extend(
        [
            "",
            "The [paired intervals](verification/panels/omega_training_pairs.csv) use 2,000 resamples of "
            "the test datasets. They measure uncertainty for these specific weights. The learning rate "
            "schedules differ between runs. The hardware and precision columns in the paired file "
            "identify GPU changes. When the hardware changes, I cannot attribute the entire difference to "
            "training duration. The [comparison with the paper](compare/index.html#prior) and the [full "
            "report](omega-compact/index.html) give the detection thresholds.",
        ]
    )
    lines.extend(compact_effects(paired_results(out, manifest, names, pairs, scores)))
    lines.extend(compact_thresholds(names, threshold_results(out, manifest, names, pairs)))
    return lines


def figure3_guide(out, manifest):
    """Describe the pooled curves separately from the two individual Table 6 cells."""
    from scripts.omega_curves import FILE, summaries
    from scripts.omega_summary import LONG, SHORT, verified

    specs = {s["report"]: s for s in manifest["secondary"]}
    lines, links = [], []
    for label, step in ((SHORT, 2000), (LONG, 40000)):
        if FILE not in specs.get("output/" + label, {}).get("report_sha256", {}):
            continue
        rows = verified(out, manifest, label, FILE)
        models = [r["model"] for r in verified(out, manifest, label, "omega_diagnostic.csv")]
        for point in summaries(rows, models, step):
            same = "Pending" if point["equal"] is None else f"{point['equal']} / 20"
            lines.append(
                f"| {num(step)} | {point['weight']}% | {point['seeds']} / {point['required']} | "
                f"{num(point['hits'])} / {num(point['slots'])} | {num(point['inferred_paper_hits'])} / "
                f"{num(point['paper_slots'])} | {same} |"
            )
        links.append(f"[{num(step)} steps]({label}/{FILE})")
    if not lines:
        return []
    return [
        "",
        "### Figure 3 · Detection across the full grid for design C",
        "",
        "The left panel groups the 30 configurations into 20 points by the product of sample size and "
        "signal-to-noise ratio. Each dataset contributes two decisions, one for x₃ and one for x₄. The "
        "totals below pool all points on the curve. The columns in Table 6 cover only two configurations.",
        "",
        "| Steps | Weight | Seeds | Observed detections | Detections inferred from the plot | Points with "
        "matching detection counts |",
        "|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "I reconstructed the [reference counts](../reference/figure3_counts.csv) from the plotted rates "
        "and the number of decisions. I compare detection counts only when all planned seeds are "
        "available. Equal counts can come from different datasets. The measurements at "
        + " and at ".join(links)
        + " retain both values of the information index, one from the plot and one from the analytical calculation.",
    ]


def interaction_table(values, extended, out=None, manifest=None):
    """Report each of Table 6's nine weight and seed combinations on a common test panel."""
    jobs = [(w, seed) for w in (0, 1, 3, 12, 30) for seed in range(2 if w else 1)]
    labels = [f"omega-{w:02d}-{seed}" for w, seed in jobs]
    metrics = ("auprc", "det_1000")

    def complete(data, n):
        return all(
            (row := data.get(("6", name, metric)))
            and row["measured"] != ""
            and int(row["available"]) == (n if metric == "auprc" else n // 30)
            for name in labels
            for metric in metrics
        )

    if not complete(values, 600):
        return []
    use_full = complete(extended, 3000)
    chosen, n = (extended, 3000) if use_full else (values, 600)
    lines = [
        "",
        "### How does interaction frequency affect selection?",
        "",
        "I trained the nine models in Table 6 for 2,000 of the 40,000 steps specified in the paper. The "
        "weight ω is the fraction of simulations devoted to pure interactions. The other six families "
        "retain their relative proportions.",
        "",
        f"AUPRC measures ranking quality on {num(n)} cases per model. Detection is the mean fraction of "
        f"the two interacting variables selected at a threshold of 0.5 across the {num(n // 30)} cases "
        "with 1,000 rows and a signal-to-noise ratio of 20. It equals 0.5 when the model selects exactly "
        "one of the two variables in each case.",
        "",
        "| Weight ω | Seed | AUPRC | Paper | Detection | Paper |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for (weight, seed), name in zip(jobs, labels, strict=True):
        cells = [f"{weight}%", str(seed)]
        for metric in metrics:
            row = chosen["6", name, metric]
            value = float(row["measured"])
            if (
                not 0 <= value <= 1
                or int(row["expected"]) != (3000 if metric == "auprc" else 100)
                or row["published"] != values["6", name, metric]["published"]
            ):
                raise ValueError(f"Inconsistent Table 6 result at {name}/{metric}")
            cells.extend((num(value, 4), row["published"]))
        lines.append("| " + " | ".join(cells) + " |")
    where = "extended" if use_full else "budget/report"
    if manifest is not None:
        spec = {r["report"]: r["report_sha256"] for r in (manifest, *manifest["secondary"])}
        digest = spec.get("output/" + where, {}).get("omega_conditions.csv")
        if digest:
            path = out / where / "omega_conditions.csv"
            if filehash(path) != digest:
                raise ValueError("Unverified interaction counts")
            lines.extend(interaction_check(read(path), chosen, labels, n // 30, where))
        if use_full and "output/omega-compact" not in spec:
            from scripts.omega_summary import threshold_results

            lines.extend(compact_thresholds(labels, threshold_results(out, manifest, labels)))
    lines.extend(
        [
            "",
            f"The [paired contrasts]({where}/omega_contrasts.csv) compare weights at a fixed seed and "
            "seeds at a fixed weight. Their detection measure pools all 30 configurations. The [full "
            "table](" + where + "/comparison.csv) lists the paper’s other metrics.",
        ]
    )
    return lines


def real_data(rows, values):
    """Check the shared observations before comparing the two OpenML panels."""
    available = {(r["study"], r["method"], r["metric"]): r for r in rows}
    details = []
    for study, table, measures in [
        ("known", "12", [("auprc", "AUPRC"), ("fdp", "False discovery proportion")]),
        (
            "response",
            "13",
            [("null_share", "Share of added variables among selections"), ("tab_ratio", "RMSE / TabPFN")],
        ),
    ]:
        for method, label in [("main-0", "Standard"), ("large", "Large")]:
            if not any((study, method, m) in available for m, _ in measures):
                continue
            for metric, title in measures:
                row = available[study, method, metric]
                initial = values[table, method, metric]
                if (
                    int(row["initial_cases"]) != int(initial["available"])
                    or int(row["full_cases"]) != int(initial["expected"])
                    or not math.isclose(float(initial["measured"]), float(row["initial"]), abs_tol=1e-12)
                ):
                    raise ValueError(f"OpenML panel mismatch for {method}/{metric}")
                details.append(
                    f"| {table} | {label} | {title} | {num(row['initial_cases'])} → {num(row['full_cases'])} | "
                    f"{num(row['initial'], 4)} | {num(row['full'], 4)} | {initial['published']} |"
                )
    if not details:
        return []
    return [
        "",
        "### Evaluations on OpenML data",
        "",
        "Table 12 uses real predictors with simulated responses and known active variables. Table 13 "
        "retains the observed responses and adds predictors with no signal. Each extension keeps the "
        "reduced model’s weights and all initial test cases.",
        "",
        "| Table | Model | Metric | Cases | Initial test | Full test | Paper |",
        "|---:|---|---|---:|---:|---:|---:|",
        *details,
        "",
        "RMSE is the root mean squared error. I take the geometric mean of the case-by-case ratios of "
        "SelectPFN’s RMSE to TabPFN’s. A ratio above 1 favors TabPFN. The [detailed "
        "results](verification/panels/extended_results.csv) distinguish the initial cases from the "
        "additional ones.",
    ]


def openml_change(rows):
    """Report within-case changes between the two complete OpenML measurements."""
    from scripts.openml_changes import MEASURES, SOURCES

    titles = {
        "auprc": "AUPRC",
        "fdp": "False discovery proportion",
        "null_share": "Share of permuted copies among selections",
        "rmse": "Final / intermediate RMSE",
    }
    data = {(r["study"], r["source"], r["metric"]): r for r in rows}
    studies = {s for s, _, _ in data}
    if (
        not studies
        or not studies.issubset(MEASURES)
        or len(data) != len(rows)
        or set(data) != {(s, src, m) for s in studies for src in ("all", *SOURCES) for m in MEASURES[s]}
    ):
        raise ValueError("Check all four OpenML sources and the aggregate")
    lines = [
        "",
        "### What changed on OpenML over the last training steps?",
        "",
        "I evaluated the weights for seed 0 at 36,662 and 80,000 steps on the same data and splits. The "
        "“Change” column subtracts the intermediate value from the final one. For RMSE, it gives the "
        "geometric mean of the error ratios. A ratio below 1 means the error was lower at the end of "
        "training.",
        "",
        "| Table | Metric | Cases | Change and 95% interval | Decreases | Ties | Increases |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for study, metrics in MEASURES.items():
        if study not in studies:
            continue
        table = 12 if study == "known" else 13
        for metric in metrics:
            ratio = metric == "rmse"
            trans = math.log if ratio else float
            all_cases = data[study, "all", metric]
            parts = [data[study, src, metric] for src in SOURCES]
            counts = ("decreases", "ties", "increases")
            for src, n in {"all": 350, **SOURCES}.items():
                row = data[study, src, metric]
                if (
                    int(row["cases"]) != n * (4 if table == 12 else 1)
                    or row["earlier"] != "36662"
                    or row["later"] != "80000"
                    or row["contrast"] != ("ratio" if ratio else "difference")
                    or sum(int(row[k]) for k in counts) != int(row["cases"])
                    or any(int(row[k]) < 0 for k in counts)
                    or not float(row["lo"]) <= float(row["estimate"]) <= float(row["hi"])
                    or (ratio and float(row["lo"]) <= 0)
                ):
                    raise ValueError("Invalid OpenML comparison")
            value = sum(int(r["cases"]) * trans(float(r["estimate"])) for r in parts) / int(
                all_cases["cases"]
            )
            if not math.isclose(
                value, trans(float(all_cases["estimate"])), abs_tol=1e-12, rel_tol=0
            ) or any(sum(int(r[k]) for r in parts) != int(all_cases[k]) for k in counts):
                raise ValueError("OpenML totals disagree")
            p, lo, hi = [num(all_cases[k], 4) for k in ("estimate", "lo", "hi")]
            lines.append(
                f"| {table} | {titles[metric]} | {num(all_cases['cases'])} | {p} [{lo}, {hi}] | "
                f"{all_cases['decreases']} | {all_cases['ties']} | {all_cases['increases']} |"
            )
    return lines + [
        "",
        "The [changes by dataset](verification/panels/openml_changes.csv) use 2,000 paired resamples. The "
        "intervals describe these splits for a single training run. Higher AUPRC means better ranking. A "
        "lower share of permuted copies can also reflect more frequent empty selections.",
    ]


def response_overview(rows, primary):
    """Verify that the source-specific results recover the full mean log ratio."""
    titles = {
        4000: "Reduced standard",
        6000: "Reduced large",
        36662: "Intermediate standard",
        80000: "Final standard",
    }
    data = {(int(r["step"]), r["source"]): r for r in rows}
    sources = {"superconduct": 100, "tecator": 50, "topo_2_1": 100, "us_crime": 100}
    steps = sorted({n for n, _ in data})
    if (
        not steps
        or len(data) != len(rows)
        or set(data) != {(n, src) for n in steps for src in ("all", *sources)}
    ):
        raise ValueError("Check each real-response model and its four data sources")
    repeated = {int(data[n, "all"]["historical_rechecks"]) for n in steps}
    if len(repeated) != 1:
        raise ValueError("Different TabPFN replay source")
    lines = [
        "",
        "### Table 13 · On which datasets are predictions more accurate?",
        "",
        f"I tested each model on the same 350 splits of four OpenML datasets. For the {repeated.pop()} "
        "earlier TabPFN results without test fingerprints, a second evaluation reproduced the same errors "
        "and let me verify the held-out observations. I count each split once. Each prediction averages "
        "64 draws. Selection at a threshold of 0.5 can be empty even when this average uses several "
        "predictors.",
        "",
        "| Model | Steps | Lower RMSE than TabPFN | Empty selection | RMSE / TabPFN and 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for step in steps:
        total = data[step, "all"]
        details = [data[step, name] for name in sources]
        for name, count in {"all": 350, **sources}.items():
            r = data[step, name]
            if (
                step not in titles
                or r["model"] != ("large" if step == 6000 else "main-0")
                or int(r["cases"]) != count
                or not 0 < float(r["lo"]) <= float(r["estimate"]) <= float(r["hi"])
                or any(
                    not 0 <= int(r[k]) <= count
                    for k in ("empty", "lower_rmse", "tied_rmse", "historical_rechecks")
                )
                or int(r["lower_rmse"]) + int(r["tied_rmse"]) > count
            ):
                raise ValueError("Invalid response panel")
        for k in ("lower_rmse", "tied_rmse", "empty", "historical_rechecks"):
            if sum(int(r[k]) for r in details) != int(total[k]):
                raise ValueError("Response counts disagree by data source")
        for k in ("selected", "nulls", "null_share", "estimate"):
            trans = math.log if k == "estimate" else float
            avg = sum(int(r["cases"]) * trans(float(r[k])) for r in details) / 350
            if not math.isclose(trans(float(total[k])), avg, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Response estimates disagree by data source")
        if step == 80000:
            ref = {
                (r["metric"], r["statistic"]): r
                for r in primary
                if r["table"] == "13" and r["row"] == "main-0" and r["coverage"] == "complete"
            }
            for key in ("selected", "nulls", "null_share", "estimate", "lo", "hi"):
                item = ref.get(("tab_ratio", key) if key in ("estimate", "lo", "hi") else (key, "estimate"))
                if not item or item["available"] != "350" or float(item["measured"]) != float(total[key]):
                    raise ValueError("Table 13 and the verified response samples differ")
        point, lo, hi = [num(total[s], 4) for s in ("estimate", "lo", "hi")]
        lines.append(
            f"| {titles[step]} | {num(step)} | {total['lower_rmse']} / 350 | {total['empty']} / 350 | {point} [{lo}, {hi}] |"
        )
    lines += [
        "",
        "| Dataset | Splits | " + " | ".join(f"{num(n)} steps" for n in steps) + " |",
        "|---|---:|" + "---:|" * len(steps),
    ]
    for name, n in sources.items():
        ratios = " | ".join(num(data[k, name]["estimate"], 4) for k in steps)
        lines.append(f"| {name} | {n} | {ratios} |")
    lines += [
        "",
        "The columns give the error ratio for each source. The [dataset-level "
        "results](verification/panels/response_pairs.csv) include errors, the number of selected "
        "variables and the variables added by permutation. Splits from the same source overlap. The "
        "intervals describe the tested splits with the weights held fixed.",
    ]
    return lines


def table9_panel(rows, pairs):
    """Keep condition-level summaries distinct from per-dataset ratio diagnostics."""
    from scripts.tab_prediction import REPEATS

    def key(r):
        return r["model"], int(r["step"]), int(r["replicates"])

    per_case = {key(r): r for r in pairs if r["group"] == "all" and r["measure"] == "bma_tab"}
    if not rows or len(rows) != len(per_case) or {key(r) for r in rows} != set(per_case):
        raise ValueError("Mismatched Table 9 coverage")
    result = [
        "",
        "### Table 9 · Prediction relative to TabPFN",
        "",
        "For each of the 144 configurations, I divide SelectPFN’s root mean squared error (RMSE), "
        "averaged over repetitions, by TabPFN’s corresponding mean. A geometric mean below 1 across these "
        "144 ratios favors SelectPFN overall. I use 64 subset draws and eight TabPFN estimators. The "
        "table gives the number of configurations with a ratio above 1.05 and the largest ratio.",
        "",
        "| Network | Steps | Repetitions | Ratio and 95% CI | Above 1.05 | Maximum |",
        "|---|---:|---:|---:|---:|---:|",
        "| Paper, standard | 80,000 | 50 | 0.946 [0.936, 0.955] | 0 / 144 | 1.039 |",
        "| Paper, large | 120,000 | 50 | 0.950 [0.936, 0.963] | 7 / 144 | 1.229 |",
    ]
    for r in rows:
        model, step, reps = key(r)
        p = per_case[key(r)]
        x, lo, hi, worst = (float(r[k]) for k in ("bma_tab", "lo", "hi", "worst"))
        count = int(r["exceed"])
        if (
            reps not in REPEATS
            or int(r["cases"]) != 144 * reps
            or p["cases"] != r["cases"]
            or p["sha256"] != r["sha256"]
            or (reps == 1 and not math.isclose(x, float(p["estimate"]), rel_tol=1e-12))
            or int(r["denominator"]) != 144
            or not 0 <= count <= 144
            or (count > 0) != (worst > 1.05)
            or not (0 < x <= worst < math.inf and 0 < lo <= hi < math.inf)
            or r["full_training"] != str(model == "main-0" and step == 80000)
            or r["complete"] != str(r["full_training"] == "True" and reps == 50)
        ):
            raise ValueError("Unexpected Table 9 estimate")
        name = (
            "Reduced large"
            if model == "large"
            else "Reduced standard"
            if step == 4000
            else "Original batches"
        )
        result.append(
            f"| {name} | {num(step)} | {reps} | {num(x, 4)} [{num(lo, 4)}, {num(hi, 4)}] | {count} / 144 | {num(worst, 4)} |"
        )
    result.extend(
        [
            "",
            "Each extension includes the preceding repetitions. The intervals come from 2,000 resamples "
            "of the [144 configurations](verification/panels/table9_settings.csv). With few repetitions, "
            "the means by configuration and their maximum vary more. The [six "
            "metrics](verification/panels/table9_estimates.csv) also cover the comparison using the true "
            "active variables and the CRPS of the predictive distribution. The [per-dataset "
            "diagnostic](verification/panels/tab_prediction_pairs.csv) separately takes the geometric "
            "mean of individual ratios on the same data.",
        ]
    )
    return result


def table9_designs(rows, settings):
    """Compare two training schedules on the longest common prefix of the same TabPFN grid."""
    from scripts.prediction_groups import groups

    def key(r):
        return r["model"], int(r["step"]), int(r["replicates"])

    totals = {key(r): r for r in rows}
    if len(totals) != len(rows) or len(settings) != 144 * len(totals):
        raise ValueError("Check Table 9 settings against all summaries")
    grids = {k: [] for k in totals}
    for r in settings:
        if key(r) not in grids:
            raise ValueError("Unexpected Table 9 settings")
        grids[key(r)].append(r)
    checked = {
        k: {
            entry["level"]: entry
            for entry in groups(totals[k], cells)
            if entry["dimension"] in ("design", "all")
        }
        for k, cells in grids.items()
    }

    def repeats(step):
        return {n for m, k, n in checked if m == "main-0" and k == step}

    shared = repeats(4000) & repeats(80000)
    if not shared:
        return []
    n = max(shared)
    keys = [("main-0", step, n) for step in (4000, 80000)]
    if totals[keys[0]]["sha256"] == totals[keys[1]]["sha256"]:
        raise ValueError("Expected distinct Table 9 training checkpoints")
    reduced, standard = (checked[k] for k in keys)
    lines = [
        "",
        "#### In which designs does SelectPFN predict better than TabPFN?",
        "",
        f"Both networks with seed 0 use the **same {num(n * 144)} datasets** and the same TabPFN "
        "predictions. For each network, I count the configurations where its mean error is strictly lower "
        "than TabPFN’s. The ratio summarizes relative errors using the geometric mean across "
        "configurations.",
        "",
        "| Design | Datasets | Ratio at 4,000 steps | Wins at 4,000 | Ratio at 80,000 steps | Wins at 80,000 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("A", "B", "C", "D", "all"):
        a, b = reduced[label], standard[label]
        name = "Overall" if label == "all" else label
        lines.append(
            f"| {name} | {num(a['cases'])} | {num(a['ratio'], 4)} | {a['lower']} / {a['settings']} | "
            f"{num(b['ratio'], 4)} | {b['lower']} / {b['settings']} |"
        )
    return lines + [
        "",
        "The model at 4,000 steps uses smaller batches. The other follows the paper’s full schedule. "
        "Batch size, training duration and hardware change together. I could not isolate their individual "
        "effects.",
    ]


def prediction_training(rows):
    """Keep the direct comparison separate from the Table 9 TabPFN denominator."""
    from scripts.prediction_training import PAIRS, PER_REPEAT, REPS

    labels = {
        80000: "Colab standard · 80,000",
        4000: "Reduced standard · 4,000",
        6000: "Reduced large · 6,000",
    }
    by_pair = {(int(r["first"]), int(r["second"])): r for r in rows}
    if set(by_pair) != set(PAIRS) or len(rows) != len(PAIRS):
        raise ValueError("Missing or repeated prediction comparison")
    weights, ratios = {}, {}
    n = int(rows[0]["repeats"])
    m = n * PER_REPEAT
    data = []
    for a, b in PAIRS:
        r = by_pair[a, b]
        for prefix, stage in (("first", a), ("second", b)):
            h = r[prefix + "_weights"]
            if len(h) != 64 or weights.setdefault(stage, h) != h:
                raise ValueError("Check prediction network identities")
        x, low, high = map(float, [r["estimate"], r["lo"], r["hi"]])
        wins, ties, cases, same = [
            int(r[k]) for k in ("setting_wins", "setting_ties", "case_wins", "case_ties")
        ]
        if (
            n not in REPS
            or int(r["repeats"]) != n
            or int(r["settings"]) != PER_REPEAT
            or int(r["cases"]) != m
            or min(wins, ties, cases, same) < 0
            or wins + ties > PER_REPEAT
            or cases + same > m
            or not (0 < x < math.inf and 0 < low <= high < math.inf)
        ):
            raise ValueError("Invalid matched Table 9 estimates")
        ratios[a, b] = x
        data.append(
            f"| {labels[a]} | {labels[b]} | {num(x, 4)} [{num(low, 4)}, {num(high, 4)}] | {wins} / "
            f"{PER_REPEAT} | {num(cases)} / {num(m)} |"
        )
    if len(set(weights.values())) != 3 or not math.isclose(
        ratios[80000, 6000] * ratios[6000, 4000], ratios[80000, 4000], rel_tol=1e-12
    ):
        raise ValueError("Unmatched networks or ratios across the three training schedules")
    return [
        "",
        "### Table 9 · Direct comparison of the three training runs",
        "",
        f"The three networks predicted responses on the **same {num(m)} datasets**, covering {n} "
        "repetitions of 144 configurations. I divide the prediction error of the first model by that of "
        "the second. A ratio below 1 favors the first.",
        "",
        "| First model and steps | Second model and steps | RMSE ratio and 95% CI | Configurations won | Datasets won |",
        "|---|---|---:|---:|---:|",
        *data,
        "",
        "I first average each model’s errors within a configuration, then take the geometric mean of the "
        "144 ratios. The intervals use 2,000 resamples of configurations. The [paired "
        "comparisons](verification/panels/prediction_training.csv) complement the comparisons with "
        "TabPFN. Network size, training duration and the amount of simulated data vary across runs. I "
        "could not isolate the effect of network size.",
    ]


def prediction_without_tabpfn(extended, primary, paired):
    """Keep the two standalone Table 9 metrics on all 7,200 cases when TabPFN is partial."""
    completed = []
    for rows, adapted in ((extended, True), (primary, False)):
        for model in ("main-0", "large"):
            metrics = {}
            for row in rows:
                if (
                    row["table"] != "9"
                    or row["row"] != model
                    or row["statistic"] != "estimate"
                    or row["metric"] not in ("mpm_oracle", "crps")
                    or row["coverage"] in ("missing", "partial")
                ):
                    continue
                metric = row["metric"]
                if (
                    metric in metrics
                    or row["coverage"] != ("reduced" if adapted else "complete")
                    or row["reduced"] != str(adapted)
                    or int(row["available"]) != 7200
                    or int(row["expected"]) != 7200
                    or not 0 < float(row["measured"]) < math.inf
                ):
                    raise ValueError(f"Inconsistent Table 9 standalone metric for {model}")
                metrics[metric] = row
            if not metrics:
                continue
            if set(metrics) != {"mpm_oracle", "crps"}:
                raise ValueError(f"Missing Table 9 standalone metric for {model}")
            steps = (
                (4000 if model == "main-0" else 6000)
                if adapted
                else (80000 if model == "main-0" else 120000)
            )
            for pair in paired:
                if (pair["model"], int(pair["step"]), int(pair["replicates"])) != (model, steps, 50):
                    continue
                if int(pair["cases"]) != 7200 or any(
                    not math.isclose(float(pair[k]), float(r["measured"]), rel_tol=1e-12)
                    for k, r in metrics.items()
                ):
                    raise ValueError(f"Different standalone and paired Table 9 metrics for {model}")
            name = "Standard" if model == "main-0" else "Large network"
            folder = "extended" if adapted else "report"
            if adapted:
                name += " (reduced)"
            mpm, crps = metrics["mpm_oracle"], metrics["crps"]
            completed.append(
                f"| [{name}]({folder}/comparison.csv) | {num(steps)} | "
                f"{num(mpm['measured'], 4)} | {num(mpm['published'], 3)} | "
                f"{num(crps['measured'], 4)} | {num(crps['published'], 3)} |"
            )
    if not completed:
        return []
    return [
        "",
        "### Table 9 · Cost of selection and quality of the predictive distribution",
        "",
        "These two metrics use all **7,200 test datasets**, with 50 repetitions for each of the 144 "
        "configurations. I compute them using SelectPFN alone. The preceding comparison gives the number "
        "of repetitions shared with TabPFN.",
        "",
        "The first ratio compares prediction error using variables selected at a threshold of 0.5 (MPM) "
        "with the error of the same network given the true active variables. A ratio of 1.10 means a 10% "
        "increase in error. The continuous ranked probability score (CRPS) compares the predictive "
        "distribution from a mixture of 64 subsets with the observed response. Lower values are better "
        "for both metrics.",
        "",
        "| Network | Steps | MPM RMSE / true-variable RMSE | Paper | CRPS | Paper |",
        "|---|---:|---:|---:|---:|---:|",
        *completed,
    ]


def prediction_panel(rows):
    from scripts.tab_prediction import REPEATS

    lines = []
    for r in rows:
        if r["group"] != "all" or r["measure"] != "bma_tab":
            continue
        cases, reps, step = (int(r[k]) for k in ("cases", "replicates", "step"))
        x, lo, hi = (float(r[k]) for k in ("estimate", "lo", "hi"))
        if reps not in REPEATS or cases != 144 * reps or not (0 < lo <= hi < math.inf and 0 < x < math.inf):
            raise ValueError("Inconsistent paired prediction summary")
        name = (
            "Reduced large"
            if r["model"] == "large"
            else "Reduced standard"
            if step == 4000
            else "Original batches"
        )
        lines.append(
            f"| {name} | {num(step)} | {num(cases)} | {num(x, 4)} | {num(lo, 4)} to {num(hi, 4)} |"
        )
    if not lines:
        return []
    return [
        "",
        "### Prediction on simulated data",
        "",
        "A geometric mean ratio below 1 favors SelectPFN over TabPFN. Each ratio compares root mean "
        "squared errors (RMSE) on the same observations. SelectPFN uses 64 draws and TabPFN uses an "
        "ensemble of eight estimators.",
        "",
        "| Model | Steps | Cases | SelectPFN / TabPFN RMSE | 95% interval |",
        "|---|---:|---:|---:|---:|",
        *lines,
        "",
        "The [paired comparisons](verification/panels/tab_prediction_pairs.csv) cover 144 configurations. "
        "Each extension includes the previous cases. The paper uses 50 repetitions per configuration. The "
        "intervals come from 2,000 resamples of the datasets with the weights held fixed.",
    ]


def support_guide(rows):
    """Keep the one-repeat comparisons separate from each model's largest available sample."""
    data = [r for r in rows if r["group"] == "all"]
    if not data:
        return []
    largest = {}
    for r in data:
        key = r["model"], r["step"]
        largest[key] = max(largest.get(key, 0), int(r["replicates"]))
    lines = [
        "",
        "### Prediction on the six designs in Table 19",
        "",
        "The least squares reference uses the true active variables. I repeated all 9,720 fits and "
        "verified the recorded errors. The comparisons use the same training data and the same 256 test "
        "rows per case. A ratio below 1 means lower prediction error for SelectPFN.",
        "",
        "| Model | Steps | Repetitions | Cases | SelectPFN / reference RMSE | 95% interval |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        model, step = r["model"], r["step"]
        repeats = int(r["replicates"])
        if repeats not in (1, largest[model, step]):
            continue
        if int(r["cases"]) != 324 * repeats or not math.isclose(
            float(r["bma_vs_ols"]), float(r["bma"]) / float(r["ols"]), rel_tol=1e-12
        ):
            raise ValueError("Check the matched Table 19 aggregate")
        kind = (
            "Reduced large"
            if model == "large"
            else "Reduced standard"
            if step == "4000"
            else "Original batches"
        )
        lines.append(
            f"| {kind} | {num(step)} | {num(repeats)} | {num(r['cases'])} | {num(r['bma_vs_ols'], 4)} | "
            f"{num(r['lo'], 4)} to {num(r['hi'], 4)} |"
        )
    lines.extend(
        [
            "",
            "This supplementary summary gives the geometric mean of the ratios and an interval from 2,000 "
            "resamples of paired cases with fixed weights. The [breakdown by design and row "
            "count](verification/panels/support_prediction_pairs.csv) also reports errors divided by the "
            "noise standard deviation, as in Table 19. The paper specifies 30 repetitions per "
            "configuration.",
        ]
    )
    return lines


def support_training(rows, comparisons):
    """Reconcile the direct ratios with both models' separately aggregated Table 19 errors."""
    from scripts.support_prediction import REPEATS

    lookup = {
        (int(r["step"]), r["group"], int(r["replicates"])): r
        for r in rows
        if r["model"] == "main-0" and r["step"] in ("4000", "80000")
    }
    reps = max((k for s, g, k in lookup if s == 80000 and g == "all" and (4000, g, k) in lookup), default=0)
    if reps not in REPEATS or reps < 5 or len(comparisons) != 19:
        raise ValueError("Missing complete matched Table 19 grids")
    by_group = {c["group"]: c for c in comparisons}
    if set(by_group) != {g for s, g, k in lookup if s == 80000 and k == reps} or len(by_group) != 19:
        raise ValueError("Wrong set of Table 19 groups")
    for group, c in by_group.items():
        short, full = (lookup[s, group, reps] for s in (4000, 80000))
        if (
            int(c["replicates"]) != reps
            or int(c["cases"]) != (324 if group == "all" else 18) * reps
            or short["cases"] != c["cases"]
            or full["cases"] != c["cases"]
            or c["adapted"] != short["sha256"]
            or c["standard"] != full["sha256"]
            or c["adapted"] == c["standard"]
        ):
            raise ValueError("Different weights or cases in the direct Table 19 comparison")
        bma = float(full["bma"]) / float(short["bma"])
        known = float(full["oracle"]) / float(short["oracle"])
        for field, ratio in (("bma", bma), ("known", known), ("relative", bma / known)):
            if not math.isclose(float(c[field]), ratio, rel_tol=1e-12) or not (
                0 < float(c[field + "_lo"]) <= float(c[field + "_hi"]) < math.inf
            ):
                raise ValueError("Inconsistent paired Table 19 errors")
    c = by_group["all"]
    lines = [
        "",
        "#### How does the main training run affect results on identical test data?",
        "",
        f"Both networks with seed 0 made predictions on the same **{num(c['cases'])} cases** from Table "
        f"19 ({reps} of 30 repetitions per configuration). I divide the error of the model at 80,000 "
        "steps by that of the reduced model at 4,000 steps. A ratio below 1 favors the model at 80,000 "
        "steps.",
        "",
        "| Predictors used | RMSE ratio | 95% interval |",
        "|---|---:|---:|",
    ]
    for field, label in (
        ("bma", "Each network averages over 64 subsets drawn using its inclusion probabilities"),
        ("known", "Both networks receive the true active variables"),
    ):
        lines.append(
            f"| {label} | {num(c[field], 4)} | {num(c[field + '_lo'], 4)} to {num(c[field + '_hi'], 4)} |"
        )
    lines.extend(
        [
            "",
            "The second row measures the remaining difference when both networks know the active "
            "variables. Batch size and training duration change together, so I could not isolate their "
            "effects. Both rows use the same 2,000 paired resamples. This [additional check by "
            "design](verification/panels/support_prediction_training.csv) adds no new simulations.",
        ]
    )
    return lines


def gp_progress(rows, pairs):
    """Compare GP agreement on the same 2,000 tasks, in percentage points."""
    plan = {
        ("budget", "gp-25k"): 1250,
        ("budget", "gp-100k"): 5000,
        ("compact", "gp-25k"): 25000,
        ("compact", "gp-100k"): 100000,
    }
    data = {}
    for r in rows:
        key = r["profile"], r["method"]
        if int(r["task_count"]) != 2000 or key not in plan:
            continue
        if key in data or (int(r["step"]), int(r["target_cells"])) != (plan[key], 16000):
            raise ValueError("Inconsistent GP schedule for paired agreement")
        data[key] = float(r["agreement"])
    lines = [
        "",
        "How much does exact agreement change on the same 2,000 datasets? I report differences in "
        "percentage points. The 95% intervals come from resampling paired datasets.",
        "",
        "| Comparison | Steps | Change in agreement | 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for left, right, label in [
        (("compact", "gp-25k"), ("budget", "gp-25k"), "Two training runs"),
        (("compact", "gp-100k"), ("budget", "gp-100k"), "Two training runs"),
        (("compact", "gp-100k"), ("compact", "gp-25k"), "Same training run"),
    ]:
        if left not in data or right not in data:
            continue
        matches = [
            p
            for p in pairs
            if p["metric"] == "agreement"
            and int(p["grid"]) == 2000
            and (p["profile"], p["method"]) == left
            and (p["reference_profile"], p["reference_method"]) == right
        ]
        if len(matches) != 1 or int(matches[0]["cases"]) != 2000:
            raise ValueError("Missing or repeated GP agreement comparison")
        diff, lo, hi, a, b = (
            float(matches[0][field]) for field in ("estimate", "lo", "hi", "value", "baseline_value")
        )
        if not (
            0 <= a <= 1
            and 0 <= b <= 1
            and -1 <= lo <= diff <= hi <= 1
            and math.isclose(a, data[left], abs_tol=1e-12)
            and math.isclose(b, data[right], abs_tol=1e-12)
            and math.isclose(diff, a - b, abs_tol=1e-12)
        ):
            raise ValueError("Paired GP agreement disagrees with the individual estimates")
        lines.append(
            f"| {label} | {num(plan[right])} → {num(plan[left])} | "
            f"{'+' if diff > 0 else ''}{num(diff * 100, 2)} | [{num(lo * 100, 2)}, {num(hi * 100, 2)}] |"
        )
    return lines if len(lines) > 5 else []


def gp_table(rows, measured):
    """Reconcile the five estimates of each long GP stage against the standalone report."""
    data = {(r["row"], r["metric"], r["statistic"]): r for r in measured if r["table"] == "7"}
    labels = {
        "mae": "Absolute error in inclusion probabilities",
        "agreement": "Agreement on the selected set",
        "unambiguous": "Agreement away from the threshold",
        "randomized": "Agreement of the random reference",
        "nll_gap": "Excess log loss",
    }
    stages = {"gp-25k": 25000, "gp-100k": 100000}
    compact = [r for r in rows if r["profile"] == "compact" and int(r["task_count"]) == 2000]
    if not compact or [r["method"] for r in compact] != list(stages)[: len(compact)]:
        raise ValueError("GP stages must start at 25,000 and follow one another")
    lines = [
        "",
        "#### Table 7 · Standard network with batches of 16,000 cells",
        "",
        "Steps 25,000 and 100,000 correspond to two evaluations of the same training run. "
        + (
            "Only the first evaluation is available."
            if len(compact) == 1
            else "Both evaluations are available."
        ),
        "",
        "The 95% intervals describe variation across test datasets. Agreement requires recovering exactly "
        "the set of variables with inclusion probabilities above 0.5 in the exact reference. The measure "
        "away from the threshold retains datasets where every reference probability is at least 0.1 from "
        "that threshold. The random reference redistributes the observed errors across variables and "
        "draws their signs at random.",
        "",
        "| Steps | Metric | Datasets | Estimate and interval | Paper |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in compact:
        name = row["method"]
        if int(row["step"]) != stages[name] or int(row["target_cells"]) != 16000:
            raise ValueError("Different GP training schedule")
        for metric, label in labels.items():
            r = data[name, metric, "estimate"]
            n = int(row["unambiguous_cases"]) if metric == "unambiguous" else 2000
            if (
                r["reduced"] != "True"
                or r["coverage"] != "reduced"
                or int(r["available"]) != 2000
                or int(r["expected"]) != 2000
                or not math.isclose(float(r["measured"]), float(row[metric]), abs_tol=1e-12)
                or not 1 <= n <= 2000
            ):
                raise ValueError("Unpaired compact GP comparison")
            value, paper = num(r["measured"], 4), num(r["published"], 3)
            if metric != "nll_gap":
                lo, hi = [data[name, metric, k] for k in ("lo", "hi")]
                if any(v["reduced"] != "True" or not v["measured"] for v in (lo, hi)):
                    raise ValueError("Missing or different GP interval")
                value += f" [{num(lo['measured'], 4)}, {num(hi['measured'], 4)}]"
                paper += f" [{num(lo['published'], 3)}, {num(hi['published'], 3)}]"
            lines.append(f"| {num(row['step'])} | {label} | {num(n)} | {value} | {paper} |")
    counts = ("exact_cases", "missed_only", "extra_only", "both_errors")
    if any(field in row for field in counts for row in compact):
        lines += [
            "",
            "Each test dataset counts once. A miss is a variable selected by the exact reference and "
            "omitted by the network. An addition is the reverse. The reference is the set selected by "
            "enumeration, which can differ from the active variables in the simulation.",
            "",
            "| Steps | Exact agreement | Misses only | Additions only | Both | Total |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in compact:
            if not all(field in row for field in counts):
                raise ValueError("Missing GP set outcomes")
            fields = [int(row[k]) for k in counts]
            if (
                min(fields) < 0
                or sum(fields) != 2000
                or not math.isclose(fields[0] / 2000, float(row["agreement"]), abs_tol=1e-12)
            ):
                raise ValueError("GP set outcomes disagree with exact agreement")
            lines.append(f"| {num(row['step'])} | " + " | ".join(map(num, fields)) + " | 2,000 |")
    lines += [
        "",
        "The [comparison with the paper](compare/index.html#gp) and the [Table 7 "
        "report](gp-compact/index.html) use the same exact reference as the [paired comparisons between "
        "schedules](verification/panels/gp_schedule_pairs.csv). Smaller batches limit the amount of "
        "training data processed at each step.",
    ]
    return lines


def budget_note(cloud):
    status = " and one active session" if cloud.get("active_at_observation") else ""
    stamp = datetime.fromisoformat(cloud["through"]).astimezone(timezone.utc).strftime("%Y-%m-%d at %H:%M")
    summary = (
        f"As of {stamp} UTC, the log recorded {cloud['released_sessions']} released sessions{status}. "
        f"Connection times and rates imply an estimated use of **{num(cloud['connected_time_units'], 2)} "
        f"units** out of the {num(cloud['cap'])} authorized. "
    )
    if cloud.get("unreconciled_display"):
        return summary + "The difference from the displayed balance needs checking before further spending."
    # A timeout can be visible on the balance even if its exact duration is unknown.
    if "remaining_before_reserve" in cloud:
        counted = cloud["cap"] - cloud["remaining_before_reserve"]
        if counted - cloud["connected_time_units"] >= 0.005:
            summary += (
                f"To stay within the cap, I count **{num(counted, 2)} units** after also accounting for "
                "the change in the available balance. "
            )
    return summary + (
        f"After setting aside {num(cloud['reserve'])} units, I estimate the [available "
        f"budget](verification/a100/allowance.json) at {num(cloud['available_after_reserve'], 2)} units."
    )


def check_panels(proof, manifest):
    """Keep live training counters separate from the most recent validated test grids."""
    for name, digest in manifest["panels"]["files"].items():
        if Path(name).name != name or filehash(proof / "panels" / name) != digest:
            raise ValueError(f"Different evaluation file {name}")


def training_notebooks(out, step):
    """Identify the requested training schedule and flag the older separate branch."""
    notes = []
    if step < 80000:
        notes.append(
            f"3. To resume the main model at step {num(step)} with the original batches, run `python -m "
            f"scripts.l4_fit notebook {step}` to prepare an inactive notebook from the verified local "
            "checkpoint."
        )
    else:
        notes.append(
            "3. Training of the standard model is complete. The final evaluations use the weights at step "
            "80,000."
        )
    notes[-1] += (
        " The [small-batch notebook](colab/SelectPFN_Continue.ipynb) covers the separate branch that "
        "started at step 48,067. I archive weights separately from measurements."
    )
    if (out / "colab/omega").is_dir():
        from scripts.build_omega import cell

        identity, source = cell()
        book = Path("colab/omega") / f"SelectPFN-omega-L4-{identity[:12]}.ipynb"
        if (out / book).is_file():
            form = load(out / book)["cells"][-1]
            if form["outputs"] or form["execution_count"] is not None or "".join(form["source"]) != source:
                raise ValueError("Check the inactive Table 6 notebook")
            notes.append(
                f"4. The [L4 notebook for Table 6]({book}) trains the variants in the planned order with "
                "the `compact` profile. Before starting, set the number of models, maximum duration and "
                "overall session cap. Disconnect the GPU after retrieving the checkpoints."
            )
    return notes


def build(out):
    proof = out / "verification"
    panel = out / "budget/report"
    info = load(panel / "panel_summary.json")
    cloud = (
        load(proof / "budget_usage.json")
        if (proof / "budget_usage.json").exists()
        else load(proof / "a100/allowance.json")
    )
    replay = load(proof / "replayed_records.json")
    manifest = load(proof / "record_manifest.json")
    if not replay["byte_identical"] or replay["records_sha256"] != manifest["archive_sha256"]:
        raise ValueError("Rebuild and verify the measured reports first")
    check_panels(proof, manifest)
    precision = {r["report"]: r for r in read(proof / "precision_by_schedule.csv") if r["table"] == "all"}
    complete = precision["output/report"]
    reduced = precision["output/budget/report"]
    saved = {(r["profile"], r["model"]): r for r in read(proof / "verified_models.csv")}
    training = read(out / "budget/training.csv")
    plans = [r for r in training if r["profile"] == "budget"]
    models = [saved.get(("budget", r["model"]), {}) for r in plans]
    count = sum(r.get("complete") == "True" for r in models)
    steps = sum(int(r.get("step", 0)) for r in models)
    neural, other = info["model"], info["control"]
    paper = saved["paper", "main-0"]
    case_table = read(proof / "panels/full_main_grid.csv")
    main = {r["method"]: r for r in case_table if r["group"] == "all" and r["metric"] == "auprc"}
    comp = read(panel / "comparison.csv")
    values = {
        (r["table"], r["row"], r["metric"]): r
        for r in comp
        if r["statistic"] == "estimate" and r["kind"] == "performance"
    }
    files = manifest["panels"]["files"]
    for name in ("comparison.csv", "jobs.csv"):
        if filehash(out / "report" / name) != manifest["report_sha256"][name]:
            raise ValueError(f"Different primary report for {name}")
    primary_rows = read(out / "report/comparison.csv")
    primary = summarize_metrics(primary_rows)
    jobs = read(out / "report/jobs.csv")
    standard = scope(primary, jobs)
    write_csv(proof / "standard_scope.csv", standard)
    extended_coverage = read(out / "extended/coverage.csv") if "extended_results.csv" in files else []
    guide = [
        "# SelectPFN · Reproduction report",
        "",
        f"This version corresponds to measurement archive `{manifest['archive_sha256'][:16]}…`. The "
        "figures below cover saved and verified results. An ongoing run may have progressed further.",
        "",
        "**I reproduced the rendering of all 59 pages. The experimental results still differ.** The [PDF "
        "check](../reference/render_audit.json) compares text and pixels at 144 dpi. Independently "
        "recomputing the tables and figures from the saved data reproduced this version’s numerical files "
        "byte for byte.",
        "",
        "[Compare results](compare/index.html) · [Tables and figures in "
        "PDF](pdf/SelectPFN-comparison.pdf) · [Dashboard](budget/index.html) · [Research "
        "report](pdf/SelectPFN-independent.pdf)",
        "",
        *standard_findings(
            primary_rows,
            jobs,
            standard,
            {
                table: read(proof / "panels" / name)
                for table, name in (("9", "table9_estimates.csv"), ("19", "support_prediction_pairs.csv"))
                if name in files
            },
        ),
        *training_guide(training, saved),
        *scope_note(standard, jobs, len(primary)),
        *interval_note(standard, out / "report"),
        "## Progress on the reduced protocol",
        "",
        "| Work | Completed | Planned |",
        "|---|---:|---:|",
        f"| Training runs | {count} | {len(plans)} |",
        f"| Parameter updates | {num(steps)} | {num(sum(int(r['updates']) for r in plans))} |",
        f"| Model evaluations | {neural['complete']} | {neural['jobs']} |",
        f"| Cases evaluated for these models | {num(neural['observed'])} | {num(neural['planned'])} |",
        f"| Comparisons with other methods | {other['complete']} | {other['jobs']} |",
        f"| Cases evaluated for comparisons | {num(other['observed'])} | {num(other['planned'])} |",
        *extension_guide(read(panel / "panel_coverage.csv"), extended_coverage),
        "",
        "Each reduced run retains the network dimensions, simulation families and maximum table sizes. It "
        "uses 5% of the updates with a batch target of 16,000 cells compared with 350,000 in the main "
        "run. The cost of an update depends on the table dimensions and the model.",
        *adapted_training(training, saved),
        "",
        "## Main results",
        "",
        "AUPRC measures how well the model ranks relevant variables. Higher values are better. Within "
        "each column, all methods use the same cases. The first 720 cases are part of the 7,200.",
        "",
        "| Model | Steps | AUPRC on 720 cases | AUPRC on 7,200 cases |",
        "|---|---:|---:|---:|",
    ]
    for name in ["main-0", "main-1", "main-2", "ablation", "large"] + sorted(
        [n for n in main if n.startswith("paper-")], key=lambda n: int(n.split("-")[1])
    ):
        if name in main:
            row = main[name]
            title = "Original batches" if name.startswith("paper-") else "Reduced · " + name
            guide.append(
                f"| {title} | {num(row['step'])} | {num(row['initial'], 4)} | {num(row['full'], 4)} |"
            )
    if all(f"main-{i}" in main for i in range(3)):
        averages = [
            statistics.mean(float(main[f"main-{i}"][key]) for i in range(3)) for key in ("initial", "full")
        ]
        guide.extend(
            [
                "",
                "Across the three training seeds, the mean for the reduced models changes from "
                f"**{num(averages[0], 4)}** to **{num(averages[1], 4)}** when I extend the test. Table 11 "
                "reports a mean of **0.750**. Increasing the number of cases has little effect on the "
                "mean.",
            ]
        )
    guide.extend(
        [
            "",
            f"I verified the main Colab run with the original batches through **{num(paper['step'])} of "
            "80,000 steps**. Table 1 reports 0.754 for the final model. "
            + (
                "Intermediate measurements cannot establish the final value."
                if int(paper["step"]) < 80000
                else f"The final model scores {num(main['paper-80000']['full'], 6)} on the 7,200 cases."
                if "paper-80000" in main
                else "I have yet to verify the final set of 7,200 cases."
            ),
        ]
    )
    if "main_intervals.csv" in files:
        guide.extend(main_report(read(proof / "panels/main_intervals.csv"), case_table, primary_rows))
    if "checkpoint_pairs.csv" in files and "full_main_contrasts.csv" in files:
        guide.extend(
            final_change(
                read(proof / "panels/checkpoint_pairs.csv"),
                read(proof / "panels/full_main_contrasts.csv"),
                case_table,
            )
        )
    if "main_designs.csv" in files:
        guide.extend(design_progress(read(proof / "panels/main_designs.csv"), case_table))
    if "design_D_sensitivity.csv" in files:
        if "design_D_by_weight.csv" not in files:
            raise ValueError("Missing design D weight audit")
        guide.extend(
            response_networks(
                read(proof / "panels/design_D_sensitivity.csv"),
                read(proof / "panels/design_D_by_weight.csv"),
            )
        )
    if "design_D_paired.csv" in files:
        guide.extend(
            response_change(
                read(proof / "panels/design_D_paired.csv"),
                read(proof / "panels/design_D_by_weight.csv"),
            )
        )
    guide.extend(low_report(primary_rows))
    if "standard_pairs.csv" in files:
        guide.extend(standard_comparisons(read(proof / "panels/standard_pairs.csv"), primary_rows))
    if "importance_pairs.csv" in files:
        guide.extend(
            importance_comparisons(read(proof / "panels/importance_pairs.csv"), primary_rows, comp)
        )
    if "permutation_ensemble.csv" in files:
        guide.extend(permutation_comparisons(read(proof / "panels/permutation_ensemble.csv")))
    if (proof / "a100/README.md").is_file():
        guide.extend(
            [
                "",
                "The [GPU report](verification/a100/README.md) distinguishes the speed trials from the "
                "main training run. The [Colab notebook](colab/gpu/SelectPFN_GPU.ipynb) resumes with the "
                "original batches at step 48,067 on a G4, L4 or T4. Run `python -m scripts.build_gpu` to "
                "rebuild its kit from the [verified starting point](colab/a100/SelectPFN-A100-48067.zip).",
            ]
        )
        if (proof / "a100/index.html").is_file() and (proof / "a100/audit.json").is_file():
            audit = load(proof / "a100/audit.json")
            if "flow" in audit:
                selection = audit["flow"]["selected"]
                gain = float(selection["speedup"])
                status = (
                    f"Throughput increased by **{num((gain - 1) * 100, 1)}%** across the two validation "
                    "windows combined."
                    if gain > 1
                    else "The validation criteria led me to keep the reference settings."
                )
                guide.extend(
                    [
                        "",
                        f"[Comparison on {audit['gpu']['name']}](verification/a100/index.html). {status} "
                        "These measurements include data generation. I used independent copies for the "
                        "trials.",
                    ]
                )
    transfer = proof / "continuation-transfer.json"
    if transfer.exists():
        saved_tail = load(transfer)
        guide.extend(
            [
                "",
                "I switched a copy of the model at step 48,067 to batches of 16,000 cells. This [separate "
                f"experiment](verification/continuation-transfer.json) reached {num(saved_tail['step'])} "
                "steps. It retains the optimizer state and learning rate schedule.",
            ]
        )
    if "full_main_blocks.csv" in files:
        guide.extend(
            [
                "",
                "[Ten independent groups of cases](verification/panels/full_main_blocks.csv) let me check "
                "how much a test with five repetitions per configuration varies with the weights held "
                "fixed.",
            ]
        )
    if "ablation_by_design.csv" in files:
        ablation = [r for r in read(proof / "panels/ablation_by_design.csv") if r["metric"] == "auprc"]
        if [r["group"] for r in ablation] != ["all", *"ABCD"]:
            raise ValueError("Incomplete matched comparison for Table 5")
        guide.extend(
            [
                "",
                "### How does changing the training mixture affect the results?",
                "",
                f"Both reduced models received {num(main['main-0']['step'])} updates. The Table 5 variant "
                "removes the pure interaction family, redistributes the weights and disables both the "
                "weak-effect regime and the omission of some main effects. For each dataset, I subtract "
                "the variant’s AUPRC from the reduced standard model’s AUPRC. A positive difference "
                "favors the reduced standard model.",
                "",
                "| Design | Paired cases | Standard | Variant | Difference | 95% interval |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ablation:
            name = "Overall" if row["group"] == "all" else row["group"]
            guide.append(
                f"| {name} | {num(row['cases'])} | {num(row['value'], 4)} | "
                f"{num(row['baseline_value'], 4)} | {num(row['estimate'], 4)} | [{num(row['lo'], 4)}, "
                f"{num(row['hi'], 4)}] |"
            )
        guide.extend(
            [
                "",
                "The paper reports a difference of 0.026 overall and 0.106 on C. The [paired "
                "intervals](verification/panels/ablation_by_design.csv) use 2,000 resamples of the cases "
                "with the weights held fixed. They do not measure variation across training runs.",
            ]
        )
    extended = {}
    sizes = [(720, "budget/report", comp)]
    if "extended_results.csv" in files:
        all_comparisons = read(out / "extended/comparison.csv")
        sizes.append((7200, "extended", all_comparisons))
        extended = {
            (r["table"], r["row"], r["metric"]): r
            for r in all_comparisons
            if r["statistic"] == "estimate" and r["kind"] == "performance"
        }
    for _, folder, _ in sizes:
        (proof_entry,) = [e for e in manifest["secondary"] if e["report"] == "output/" + folder]
        if filehash(out / folder / "comparison.csv") != proof_entry["report_sha256"]["comparison.csv"]:
            raise ValueError(f"Different comparison in {folder}")
    guide.extend(large_comparison(sizes))
    if "extended_results.csv" in files:
        guide.extend(seed_table(all_comparisons))
    checkpoints = (
        read(proof / "panels/checkpoint_estimates.csv") if "checkpoint_estimates.csv" in files else []
    )
    guide.extend(recovery_progress(checkpoints, values))
    if "standard_support.csv" in files:
        guide.extend(recovery_final(read(proof / "panels/standard_support.csv"), primary_rows))
        if "design_D_recovery.csv" in files:
            guide.extend(recovery_draws(read(proof / "panels/design_D_recovery.csv")))
    guide.extend(interaction_table(values, extended, out, manifest))
    guide.extend(comparison_compact(out, manifest))
    guide.extend(figure3_guide(out, manifest))
    guide.extend(interaction_progress(checkpoints))
    if "standard_sweep.csv" in files:
        guide.extend(final_sweep(read(proof / "panels/standard_sweep.csv"), primary_rows))
    guide.extend(knockoff_table(values, extended, out, manifest))
    guide.extend(calibration_table(out, manifest))
    if "extended_results.csv" in files:
        guide.extend(real_data(read(proof / "panels/extended_results.csv"), values))
    if "response_pairs.csv" in files:
        guide.extend(response_overview(read(proof / "panels/response_pairs.csv"), primary_rows))
    if "openml_changes.csv" in files:
        guide.extend(openml_change(read(proof / "panels/openml_changes.csv")))
    if "table9_estimates.csv" in files:
        if "table9_settings.csv" not in files or "tab_prediction_pairs.csv" not in files:
            raise ValueError("Missing Table 9 settings or matched pairs")
        prediction_rows = read(proof / "panels/table9_estimates.csv")
        guide.extend(
            table9_panel(
                prediction_rows,
                read(proof / "panels/tab_prediction_pairs.csv"),
            )
        )
        guide.extend(table9_designs(prediction_rows, read(proof / "panels/table9_settings.csv")))
        guide.extend(
            prediction_without_tabpfn(
                all_comparisons if "extended_results.csv" in files else [], primary_rows, prediction_rows
            )
        )
    elif "tab_prediction_pairs.csv" in files:
        guide.extend(prediction_panel(read(proof / "panels/tab_prediction_pairs.csv")))
    if "prediction_training.csv" in files:
        guide.extend(prediction_training(read(proof / "panels/prediction_training.csv")))
    if "support_prediction_pairs.csv" in files:
        matched_predictions = read(proof / "panels/support_prediction_pairs.csv")
        guide.extend(support_guide(matched_predictions))
        if "support_prediction_training.csv" in files:
            guide.extend(
                support_training(
                    matched_predictions, read(proof / "panels/support_prediction_training.csv")
                )
            )
    if "gp_schedules.csv" in files:
        guide.extend(
            [
                "",
                "### Gaussian processes",
                "",
                "Table 7 compares inclusion probabilities with a reference calculated by enumeration. "
                "Lower mean absolute error and higher agreement on the selected set are better.",
                "",
                "| Reduced model on 500 cases | Steps in the paper | Mean error | Paper | Agreement | Paper |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, title, paper_step in [
            ("gp-25k", "Standard · 1,250 steps", 25000),
            ("gp-100k", "Standard · 5,000 steps", 100000),
            ("gp-large", "Large · 4,000 steps", 80000),
        ]:
            a, b = (values["7", name, m] for m in ("mae", "agreement"))
            if a["measured"] and b["measured"]:
                guide.append(
                    f"| {title} | {num(paper_step)} | {num(a['measured'], 4)} | {num(a['published'], 3)} | "
                    f"{num(b['measured'], 4)} | {num(b['published'], 3)} |"
                )
        guide.extend(
            [
                "",
                "[Results by training duration](verification/panels/gp_schedules.csv). The initial tests "
                "use 500 cases. I report extensions to 2,000 cases separately.",
            ]
        )
        expanded = [
            r
            for r in read(proof / "panels/gp_schedules.csv")
            if r["profile"] in ("budget", "compact") and int(r["task_count"]) == 2000
        ]
        if expanded:
            guide.extend(
                [
                    "",
                    "The following results cover all 2,000 cases in the test protocol. The training "
                    "target remains 16,000 cells per update.",
                    "",
                    "| Model | Steps | Mean error | Agreement | Agreement when the reference selects at least one variable |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for row in expanded:
                label = "Large" if row["method"] == "gp-large" else "Standard"
                guide.append(
                    f"| {label} | {num(row['step'])} | {num(row['mae'], 4)} | {num(row['agreement'], 4)} | "
                    f"{num(row['reference_nonempty_agreement'], 4)} |"
                )
            for spec in manifest["secondary"]:
                if spec["report"] != "output/gp-compact":
                    continue
                path = out / "gp-compact/comparison.csv"
                if filehash(path) != spec["report_sha256"]["comparison.csv"]:
                    raise ValueError("Unverified GP comparison table")
                guide.extend(gp_table(expanded, read(path)))
                guide.extend(gp_progress(expanded, read(proof / "panels/gp_schedule_pairs.csv")))
    guide.extend(
        [
            "",
            "## How closely do the numbers agree?",
            "",
            f"- The reduced protocol provides **{reduced['observed']} of 848 estimates**. Of these, "
            f"{reduced['meets_point']} match the published rounding or inequality. Of the "
            f"{reduced['observed_with_uncertainty']} estimates with all associated statistics available, "
            f"{reduced['meets_with_uncertainty']} also match on those statistics.",
            f"- At the original scale, **{complete['original_scale_match']} of "
            f"{complete['original_scale']} fully comparable estimates** agree on all associated "
            "statistics. These results include reference methods. Counts overlap across protocols.",
            "- The 848 estimates include results repeated across tables. I track sample sizes separately. "
            "Agreement after rounding does not establish exact agreement before rounding.",
            "- The [public sources](verification/public_material.json) I consulted do not provide the "
            "author’s weights or the exact simulation hashing convention. The draw of the network weights "
            "for design D remains unknown. The text and Table 20 report different bounds for the same "
            "comparison with LinearPFN, 0.054 and 0.053.",
            "",
            "## Budget and resuming work",
            "",
            budget_note(cloud),
            "",
            "1. To recompute the results without training, open the [CPU "
            "notebook](../docs/notebooks/archive/SelectPFN_Replay.ipynb) in Colab with **SelectPFN-records.zip** from the same "
            "release.",
            "2. To reproduce the reduced protocol, use the [budget notebook](../docs/notebooks/SelectPFN_Budget.ipynb). "
            "Check the rate and remaining time before using paid resources.",
            *training_notebooks(out, int(paper["step"])),
            "",
            "## Detailed coverage",
            "",
            "| Model | Verified updates | Reduced target |",
            "|---|---:|---:|",
        ]
    )
    for plan, state in zip(plans, models, strict=True):
        guide.append(f"| {plan['model']} | {num(state.get('step', 0))} | {num(plan['updates'])} |")
    guide.extend(
        [
            "",
            "The [evaluation ledger](budget/report/panel_coverage.csv) lists completed and outstanding "
            "cases by study and method. The [full comparison](compare/results.csv) retains unrounded "
            "results, sample sizes and missing measurements.",
        ]
    )
    (out / "BILAN.md").write_text("\n".join(guide) + "\n")


if __name__ == "__main__":
    build(Path("output"))
