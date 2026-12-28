"""Read verified long and short runs from the raw-record replay for the report."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib.colors import HexColor

from scripts.budget_pages import table
from scripts.research_report import BLUE, INK, LINE, MUTED, PALE, RUST, TEAL, WIDTH, M

PANELS = Path("output/verification/panels")
SHORT = 4000
METRICS = ("auprc", "tpr", "fdp", "exact")
DISPLAY = {
    "main-0": "Reduced seed 0",
    "main-1": "Reduced seed 1",
    "main-2": "Reduced seed 2",
    "ablation": "Prior ablation",
    "large": "Larger model",
    "dc": "DC-SIS",
    "gpard": "GP-ARD",
    "group": "Group-MCP",
    "hsic": "HSIC-Lasso",
    "lassonet": "LassoNet",
    "lasso": "Lasso",
    "enet": "Elastic net",
    "sparse": "Sparse BNN",
    "bart": "BART",
    "dart": "DART",
}
SELECTION = (
    ("main", "auprc", "Main ranking"),
    ("low", "auprc", "Low-dimensional ranking"),
    ("support", "exact", "Exact support"),
    ("support", "fnr", "False negative rate"),
    ("support", "fpr", "False positive rate"),
    ("sweep", "hit34", "Interaction hit rate"),
    ("sweep", "hit12", "Main-effect hit rate"),
    ("known", "auprc", "Real predictors, AUPRC"),
    ("known", "fdp", "Real predictors, FDP"),
    ("calibration", "ece", "Calibration error"),
    ("calibration", "auprc", "Pooled calibration AUPRC"),
    ("response", "null_share", "Real responses, null share"),
)
PREDICTION = (
    ("prediction", "bma_rmse", "Averaged model"),
    ("prediction", "mpm_rmse", "Median probability model"),
    ("prediction", "oracle_rmse", "Oracle support"),
    ("support_predict", "ratio_noise", "Support grid / noise"),
    ("response", "rmse", "Real responses"),
)


def records(name):
    with (PANELS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def format_interval(row, digits=4):
    if not row["lo"]:
        return "Pooled"
    return f"[{float(row['lo']):.{digits}f}, {float(row['hi']):.{digits}f}]"


def reference():
    return {
        r["metric"]: r["published"]
        for r in table("comparison.csv")
        if r["table"] == "1" and r["row"] == "main-0" and r["statistic"] == "estimate"
    }


def main_samples():
    cases = {int(r["step"]): r for r in records("checkpoint_cases") if r["study"] == "main"}
    scores = {
        (int(r["step"]), r["metric"]): float(r["estimate"])
        for r in records("checkpoint_estimates")
        if r["study"] == "main" and r["group"] == "all"
    }
    steps = sorted(cases)
    if not steps or steps[0] != SHORT or len(steps) < 2:
        raise ValueError("Need both schedules for the checkpoint comparison")
    return steps, cases, scores


def line_chart(r, steps, scores):
    """Independent reduced fit as a separate marker, saved original run as a line."""
    keys = [
        ("auprc", "AUPRC", TEAL),
        ("tpr", "True positive rate", BLUE),
        ("exact", "Exact recovery", RUST),
        ("fdp", "False discovery", INK),
    ]
    for i, (_, name, color) in enumerate(keys):
        x = M + 125 * i
        r.rect(x, r.y - 1, 7, 7, color)
        r.text(x + 12, r.y, name, 8.2, "Bold", color)
    r.y -= 19
    left = M + 26
    pitch = (WIDTH - 28) / len(steps)
    h = 123
    r.rect(left, r.y - h, pitch, h, PALE)
    for i in range(5):
        value = i * 0.25
        y = r.y - h * (1 - value)
        r.rule(y, left, WIDTH - 28, LINE)
        r.text(left - 5, y - 2.5, f"{value:.2f}", 7.7, "Body", MUTED, "right")
    for i, k in enumerate(steps):
        x = left + (i + 0.5) * pitch
        r.text(x, r.y - h - 14, f"{k:,}", 8.6, "Bold", INK, "center")
        r.text(
            x,
            r.y - h - 26,
            "Reduced" if i == 0 else ("Final" if k == 80000 else "Interim"),
            7.7,
            "Body",
            MUTED,
            "center",
        )
    for key, _, color in keys:
        previous = None
        r.c.setLineWidth(1.4)
        r.c.setStrokeColor(HexColor(color))
        for i, k in enumerate(steps):
            value = scores[k, key]
            if not 0 <= value <= 1:
                raise ValueError("Unexpected probability")
            x, y = left + (i + 0.5) * pitch, r.y - h * (1 - value)
            if i > 1:
                r.c.line(*previous, x, y)
            r.ink(color)
            r.c.circle(x, y, 2.6, stroke=0, fill=1)
            previous = (x, y)
    r.y -= h + 44


def training(r):
    steps, cases, scores = main_samples()
    latest = steps[-1]
    effect = next(
        v
        for v in records("checkpoint_pairs")
        if (v["study"], v["group"], v["metric"], int(v["step"]), int(v["baseline"]))
        == ("main", "all", "auprc", latest, SHORT)
    )
    r.start(
        "Training   /   Paired comparison",
        "What a longer run changes",
        "Every point uses the same 720 simulated datasets, five per setting. The shaded column is a separate fit. The connected points follow a single Colab run with the original batch target and curriculum.",
    )
    r.box(
        f"Mean AUPRC at {latest:,} updates is {scores[latest, 'auprc']:.4f}",
        f"The difference from the reduced fit is {float(effect['estimate']):+.4f}, with a paired 95% interval of {format_interval(effect)}. This comparison combines changes in training length, batch size, hardware and numerical precision.",
    )
    r.heading("Ranking and selection across saved checkpoints")
    line_chart(r, steps, scores)
    r.note(
        "The horizontal axis lists updates in order, with equal spacing between checkpoints. Higher values indicate better performance except for the false discovery proportion (FDP)."
    )
    r.heading("Training inputs and mean test scores")
    data = []
    for k in steps:
        row = cases[k]
        data.append(
            [
                f"{k:,}",
                f"{int(row['tasks']):,}",
                f"{int(row['cells']) / 1e9:.3f}",
                *[f"{scores[k, m]:.4f}" for m in METRICS],
            ]
        )
    ref = reference()
    data.append(["Paper", "—", "—", *[ref[m] for m in METRICS]])
    r.table(
        ["Updates", "Tasks", "Cells (bn)", "AUPRC", "TPR", "FDP", "Exact"],
        data,
        [70, 85, 86, 67, 65, 65, 65],
        accent=(3,),
        dy=17,
    )
    r.note(
        "TPR is the share of active predictors recovered. Exact recovery requires the whole selected set to be correct. Table 1 of the paper uses 7,200 cases after 80,000 updates. The paper values are shown for context."
    )
    r.note(
        "All checkpoints were evaluated locally with the same BF16 implementation. An interim score can exceed the published value before training finishes. The final score cannot be inferred by extrapolating these points."
    )


def other_studies(r):
    rows = [a for a in records("checkpoint_pairs") if a["group"] == "all" and int(a["baseline"]) == SHORT]
    # Use the most recent single checkpoint that covers all available studies.
    wanted = {q["study"] for q in rows}
    eligible = [
        k
        for k in sorted({int(a["step"]) for a in rows})
        if {q["study"] for q in rows if int(q["step"]) == k} == wanted
    ]
    if not eligible:
        raise ValueError("A common evaluation checkpoint is required")
    k = eligible[-1]
    lookup = {(a["study"], a["metric"]): a for a in rows if int(a["step"]) == k}

    def format_table(spec, ratio):
        cells = []
        for study, metric, label in spec:
            if (study, metric) not in lookup:
                continue
            a = lookup[study, metric]
            if (a["effect"] == "ratio") != ratio:
                raise ValueError("Mixed contrasts")
            change = float(a["estimate"])
            cells.append(
                [
                    label,
                    f"{int(a['cases']):,}",
                    f"{float(a['baseline_value']):.4f}",
                    f"{float(a['value']):.4f}",
                    f"{change:.4f}" if ratio else f"{change:+.4f}",
                    format_interval(a),
                ]
            )
        r.table(
            ["Measure", "Cases", "4,000", f"{k:,}", "Ratio" if ratio else "Change", "Paired 95% interval"],
            cells,
            [153, 45, 57, 57, 61, 115],
            size=8.1,
            dy=17,
            accent=(4,),
        )

    r.start(
        "Training   /   Generalization",
        "Where the gains carry over",
        f"The same two seed-zero models are compared throughout. The {k:,}-step checkpoint is the latest one available across these studies. Each row uses the preselected balanced panel for that study.",
    )
    r.heading("Ranking and selection")
    format_table(SELECTION, False)
    r.note(
        "Change is the later estimate minus the reduced estimate. Lower error rates, FDP and null shares are better. Calibration pools all predictor scores across datasets and uses ten bins. The pooled rows have no bootstrap interval here."
    )
    r.heading("Predictive error")
    format_table(PREDICTION, True)
    r.note(
        "Ratios divide the geometric mean root mean squared error of the longer fit by that of the reduced fit. A value below one favors the longer fit. Prediction uses the same held-out rows and 64 posterior draws per case."
    )
    r.box(
        "What the intervals cover",
        "Each of 2,000 bootstrap samples resamples entire datasets in pairs, holding the trained networks fixed. The intervals describe variation across these cases. They omit training-seed variation and have no adjustment for multiple comparisons.",
    )
    r.note(
        "Synthetic and real-data fingerprints were checked before matching. The calibration files store task identifiers, shapes, signal levels, dependence, families and active sets instead of feature hashes."
    )


def label(name):
    if name.startswith("paper-"):
        k = int(name.split("-")[1])
        return ("Final " if k == 80000 else "Interim ") + f"{k:,}"
    return DISPLAY.get(name, name.upper())


def full(r):
    raw = records("full_main_grid")
    all_rows = {(z["method"], z["metric"]): z for z in raw if z["group"] == "all"}
    contrasts = {(z["method"], z["baseline"], z["metric"]): z for z in records("full_main_contrasts")}
    candidates = list(dict.fromkeys(z["method"] for z in raw if z["origin"] != "control"))
    controls = [name for name, metric in all_rows if metric == "auprc" and name not in candidates]
    anchors = [name for name in candidates if name.startswith("paper-")]
    best = max(controls, key=lambda m: float(all_rows[m, "auprc"]["full"]))
    if not anchors:
        raise ValueError("A larger training run is required")
    latest = anchors[-1]
    diff = contrasts[latest, "main-0", "auprc"]
    r.start(
        "Sample size   /   Main simulation",
        "All 7,200 evaluation cases",
        "This check changes only the number of test datasets. It keeps the original five replicates in each setting, then adds the other 45. The two subsets are disjoint. The full estimate weights every dataset equally.",
    )
    r.heading("AUPRC by training run and evaluation sample")
    values = []
    for name in candidates + [best]:
        a = all_rows[name, "auprc"]
        values.append(
            [
                label(name),
                *[f"{float(a[k]):.4f}" for k in ("initial", "additional", "full")],
                f"{float(a['change']):+.4f}",
                f"{float(all_rows[name, 'fdp']['full']):.4f}" if (name, "fdp") in all_rows else "—",
                f"{float(all_rows[name, 'exact']['full']):.4f}" if (name, "exact") in all_rows else "—",
            ]
        )
    r.table(
        ["Run", "First 720", "New 6,480", "All 7,200", "Shift", "FDP", "Exact"],
        values,
        [133, 65, 71, 70, 57, 55, 55],
        size=8.2,
        dy=16,
        accent=(3,),
    )
    r.note(
        f"Shift is the full-sample AUPRC minus the first 720 estimate. FDP and exact recovery use all 7,200 cases. {label(best)} is the highest-scoring of {len(controls)} completed classical comparisons by full-sample AUPRC. That selection is descriptive."
    )
    r.box(
        f"{label(latest)} compared with reduced seed 0",
        f"At the original test count, the mean paired AUPRC difference is {float(diff['estimate']):+.4f}, with a 95% interval of {format_interval(diff)}. The paper reports {reference()['auprc']} for the primary 80,000-step model.",
    )
    r.heading("Matched AUPRC contrasts across all 7,200 cases")
    pairs = [
        ("main-0", "ablation"),
        ("main-0", "large"),
        ("main-0", "main-1"),
        ("main-0", "main-2"),
        (latest, "main-0"),
        (latest, best),
    ]
    if len(anchors) > 1:
        pairs.append((latest, anchors[-2]))
    data = []
    for a, b in pairs:
        if (a, b, "auprc") not in contrasts:
            continue
        v = contrasts[a, b, "auprc"]
        data.append([label(a), label(b), f"{float(v['estimate']):+.4f}", format_interval(v)])
    r.table(
        ["Run", "Comparison", "Difference", "Paired 95% interval"],
        data,
        [133, 137, 89, 144],
        dy=16,
        accent=(2,),
        align=["left", "left", "right", "right"],
    )
    r.note(
        "Positive differences favor the first run. Each resample pairs cases by simulation identifier and verified input fingerprint. The sample extension uses independently reconstructed data. The author's exact random inputs are unavailable."
    )


def gp_profiles(r):
    data = records("gp_schedules")

    def name(entry):
        base = {"short": "Pilot", "budget": "Adapted", "compact": "Long"}[entry["profile"]]
        if entry["method"] == "gp-large":
            return base + " large"
        return base + " small"

    def val(d, k):
        return f"{float(d[k]):.4f}"

    small = [d for d in data if d["task_count"] == "500"]
    large = [d for d in data if d["task_count"] == "2000"]
    first = next(d for d in small if d["method"] == "gp-25k" and d["profile"] == "budget")
    miss = int(first["empty"])
    n_empty = int(first["empty_reference"])
    r.start(
        "Training   /   GP posterior",
        "When the model selects nothing",
        "The exact GP comparison enumerates the latent support and kernel choices. The median probability model keeps variables whose posterior inclusion probabilities exceed 0.5. It can be empty.",
    )
    r.box(
        f"At 1,250 adapted updates, {miss} of 500 predictions are empty",
        f"The exact median model is empty in {n_empty} cases. Always selecting nothing would agree in {n_empty / 500:.1%} of cases. The adapted fit agrees in {float(first['agreement']):.1%} and recovers {int(first['nonempty_correct'])} of {500 - n_empty} nonempty models. Its estimated probabilities range from {val(first, 'min_p')} to {val(first, 'max_p')}.",
    )
    r.heading("Common first 500 GP tasks")
    main = []
    for d in small:
        main.append(
            [
                name(d),
                f"{int(d['step']):,}",
                f"{int(d['target_cells']):,}",
                val(d, "mean_p"),
                f"{float(d['within_sd']):.2g}",
                str(d["empty"]),
                val(d, "mae"),
                val(d, "agreement"),
            ]
        )
    r.table(
        ["Schedule", "Updates", "Cells", "Mean PIP", "Within SD", "Empty", "MAE", "Agree"],
        main,
        [99, 62, 56, 60, 66, 47, 55, 57],
        dy=16,
        accent=(7,),
    )
    r.note(
        "Cells is the batch target. Mean PIP pools all predictor scores. Within SD averages their standard deviation within each task. MAE is mean absolute error relative to exact inclusion probabilities. Agree requires identical selected sets."
    )
    if large:
        r.heading("Original evaluation count of 2,000 GP tasks")
        full_rows = [
            [
                name(d),
                f"{int(d['step']):,}",
                f"{int(d['empty']):,}",
                val(d, "mae"),
                val(d, "agreement"),
                val(d, "unambiguous"),
                val(d, "nll_gap"),
            ]
            for d in large
        ]
        r.table(
            ["Schedule", "Updates", "Empty", "MAE", "Agree", "No ties", "NLL gap"],
            full_rows,
            [113, 67, 57, 65, 64, 67, 75],
            dy=16,
            accent=(4,),
        )
        r.note(
            "No ties keeps tasks where all exact inclusion probabilities are at least 0.1 away from 0.5. The negative log likelihood gap is relative to the exact predictive mixture. Lower is better. The full panel includes the first 500 cases."
        )
    r.note(
        "The small fits use width 128 and the large fit uses width 256. The pilot and adapted schedules use 5% of the updates. The exploratory long run keeps the original updates with a smaller batch. Its results enter only after a complete evaluation. Table 7 reports agreement of 0.780, 0.820 and 0.846 for the small first, small final and large models."
    )


def compact_interactions(r):
    """Report only the verified pairs available in this particular snapshot."""
    from scripts.omega_summary import duration_result
    from scripts.release_status import load

    manifest = load(PANELS.parent / "record_manifest.json")
    results = duration_result(PANELS.parent.parent, manifest)
    if results is None:
        raise ValueError("No complete Table 6 comparisons in this archive")
    names, pairs, scores, _ = results
    r.start(
        "Table 6   /   Reduced batch size",
        "Learning to detect pure interactions",
        f"Of nine planned variants, {len(names)} completed both training schedules and all 3,000 "
        "tests. Each comparison uses the same prior weight, seed and test data. Both fits target "
        "16,000 input cells per batch. The paper targets 350,000.",
    )
    labels = {name: f"{int(name[6:8])}%    /    {name[-1]}" for name in names}
    ranking, detection = [], []

    def threshold(s):
        if s == "not reached":
            return "NR"
        if s.startswith("<"):
            return s
        return f"{float(s):,.1f}"

    for name in names:
        trial = pairs[name, "auprc"]
        ranking.append(
            [
                labels[name],
                f"{float(trial['initial']):.4f}",
                f"{float(trial['extended']):.4f}",
                scores["6", name, "auprc"]["published"],
                f"{float(trial['estimate']):+.4f}",
                f"[{float(trial['lo']):+.4f},  {float(trial['hi']):+.4f}]",
            ]
        )
        line = [labels[name]]
        for metric in ("det_800", "det_1000"):
            row = scores["6", name, metric]
            line.extend([f"{float(row['measured']):.3f}", row["published"]])
        for metric in ("t50_34", "t50_12"):
            row = scores["6", name, metric]
            line.extend([threshold(row["measured"]), threshold(row["published"])])
        detection.append(line)
    r.heading("Variable ranking on 30 settings with 100 replicates each")
    r.table(
        ["Weight / seed", "2,000", "40,000", "Paper", "Change", "95% paired interval"],
        ranking,
        [93, 69, 69, 65, 69, 141],
        dy=16,
        accent=(2, 4),
    )
    r.note(
        "Values are mean areas under the precision–recall curve. Change is the longer fit minus "
        "the shorter fit. Intervals use 2,000 resamples of test datasets and hold the fitted "
        "networks fixed. Training hardware and the learning rate schedule also differ."
    )
    r.heading("Detection and 50% thresholds after 40,000 updates")
    r.table(
        ["Weight / seed", "800, 5", "Paper", "1,000, 20", "Paper", "T34", "Paper", "T12", "Paper"],
        detection,
        [79, 53, 47, 59, 47, 58, 52, 58, 52],
        dy=16,
        accent=(1, 3, 5, 7),
    )
    r.note(
        "The first two comparisons give the fraction of interaction features selected at a "
        "probability above 0.5. Each setting specifies sample size and signal-to-noise ratio. "
        "Both variables count separately on each of the 100 datasets."
    )
    r.note(
        "T34 and T12 give the signal indices at 50% detection for the interactions and main "
        "effects respectively. NR means the fitted curve did not reach 50% within the grid. "
        "The less-than sign gives a lower grid limit. Published comparisons use the same seed."
    )
    r.box(
        "What the prior weight controls",
        "The weight sets how often a pure-interaction task is drawn during training. At zero, "
        "the six remaining families retain their relative frequencies. The separate prior "
        "ablation also changes how some of those families generate a response.",
    )
