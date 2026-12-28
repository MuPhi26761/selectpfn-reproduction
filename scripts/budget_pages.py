"""Typeset the measured resource-limited panels in the independent report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path("output/budget")
PANEL = BASE / "report"


def table(name):
    with (PANEL / name).open() as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text())


def plan(r):
    data = read(PANEL / "panel_summary.json")
    totals = read(BASE / "design.json")["profiles"]
    runs = read(BASE.parent / "verification/models-budget.json")["runs"]
    records = table("panel_coverage.csv")
    completed = sum(run["complete"] for run in runs.values())
    updates = sum(run["last"]["step"] for run in runs.values())
    r.start(
        "Colab   /   Reduced training",
        "What fits the compute budget",
        "One main run targets the original 80,000 updates. A separate experiment preserves the model dimensions, priors, original training seeds and full range of input shapes while cutting the number of updates and tasks.",
    )
    m, c = data["model"], data["control"]
    r.box(
        f"{completed} of 17 training schedules complete at the reduced budget",
        f"Verified checkpoints cover {updates:,} of 52,000 planned updates. The panel includes {m['observed']:,} of {m['planned']:,} neural evaluations and {c['observed']:,} of {c['planned']:,} comparison records. The original scale and the earlier pilot are counted separately.",
    )
    r.heading("Training design across all 17 runs")
    design = []
    for label, key, batch, shape in (
        ("Original", "paper", "350,000", "1,000 × 500"),
        ("Adapted", "budget", "16,000", "1,000 × 500"),
        ("Earlier pilot", "short", "4,096", "400 × 100"),
    ):
        a = totals[key]
        design.append(
            [label, shape, batch, f"{a['updates']:,}", f"{a['tasks']:,}", f"{a['cells'] / 1e9:,.3f}"]
        )
    r.table(
        ["Schedule", "Max. n × p", "Batch target", "Updates", "Datasets", "Cells (bn)"],
        design,
        [86, 94, 84, 73, 87, 73],
        accent=(3,),
        dy=18,
    )
    r.note(
        "Cells count generated feature values, including both halves of each knockoff table. Task sizes can exceed the batch target. The adapted plan uses 0.38% of the original input cells. Actual computing time also depends on the architecture, shapes, hardware and evaluation workload."
    )
    r.heading("Preselected evaluation panels")
    rows = []
    for st, label in (
        ("main", "Main ranking"),
        ("low", "Low dimensional"),
        ("support", "Support recovery"),
        ("sweep", "Interaction sweep"),
        ("known", "Real predictors"),
        ("response", "Real responses"),
        ("prediction", "Main prediction"),
        ("support_predict", "Support prediction"),
        ("calibration", "Calibration"),
        ("gp", "GP posterior"),
        ("knockoff", "Knockoffs"),
        ("sign", "Sign swaps"),
    ):
        group = [s for s in records if s["role"] == "model" and s["study"] == st]

        def total(key):
            return f"{sum(int(s[key]) for s in group):,}"

        rows.append(
            [
                label,
                str(len(group)),
                group[0]["settings"],
                total("paper"),
                total("target"),
                total("observed"),
            ]
        )
    r.table(
        ["Study", "Jobs", "Settings", "Original", "Adapted", "Observed"],
        rows,
        [155, 49, 65, 83, 75, 79],
        accent=(5,),
        dy=16,
    )
    r.note(
        "Each job evaluates one model checkpoint in a study. Both GP milestones are counted. Settings for the knockoff experiment include both constructions. The totals count model–dataset pairs, so the same dataset may appear more than once."
    )
    r.para(
        "The first replicates of each setting are fixed before scoring. The three main seeds share evaluation inputs. All 64 subset draws are retained for prediction. Fewer training examples can alter calibration and selection. Fewer test cases increase uncertainty.",
        size=9.2,
    )


def results(r):
    data = table("comparison.csv")
    found = {(int(a["table"]), a["row"], a["metric"]): a for a in data if a["statistic"] == "estimate"}
    r.start(
        "Colab   /   Estimated effects",
        "Performance at reduced cost",
        "These values use the definitions of the published tables on a smaller training and evaluation budget. The reported sample size is the number of completed cases contributing to each estimate.",
    )
    rows = []
    for t, name, k, description in (
        (1, "main-0", "auprc", "Main AUPRC"),
        (1, "large", "auprc", "Large AUPRC"),
        (1, "main-0", "fdp", "Main false discovery proportion"),
        (3, "main-0", "auprc", "Low-dimensional AUPRC"),
        (4, "C-800", "main-0_exact", "Exact support, C at n = 800"),
        (5, "ablation", "auprc", "AUPRC after prior ablation"),
        (7, "gp-25k", "agreement", "GP agreement at 1,250 updates"),
        (7, "gp-100k", "agreement", "GP agreement at 5,000 updates"),
        (7, "gp-large", "agreement", "Large GP agreement"),
        (8, "main-0", "ece", "Main calibration error"),
        (9, "main-0", "bma_tab", "Main RMSE / TabPFN"),
        (10, "small-exact-knockoff", "fdr_10", "Small support, exact copies, FDR at 10%"),
        (11, "mean", "auprc", "Mean AUPRC across seeds"),
        (12, "main-0", "auprc", "AUPRC on real predictors"),
        (13, "main-0", "null_share", "Selected null share on real responses"),
        (13, "main-0", "tab_ratio", "Real-response RMSE / TabPFN"),
    ):
        a = found[t, name, k]
        if a["measured"]:
            value = float(a["measured"])
            rows.append(
                [
                    str(t),
                    description,
                    f"{int(a['available']) // (3 if t == 11 else 1):,}",
                    a["published"],
                    f"{value:.4f}",
                    f"{value - float(a['published']):+.4f}",
                ]
            )
    r.table(
        ["Table", "Outcome", "Cases", "Paper", "Adapted", "Change"],
        rows,
        [46, 215, 58, 58, 69, 62],
        dy=17,
        align=["left", "left", "right", "right", "right", "right"],
        accent=(4,),
    )
    r.note(
        "Change is the adapted estimate minus the printed value. A larger AUPRC, support recovery or GP agreement indicates better performance. For error, false discoveries and RMSE ratios, lower values are better. A ratio of one means the two methods have equal geometric mean errors."
    )
    contrasts = table("paired_effects.csv")
    rows = []
    for name, other, label in (
        ("main-0", "lasso", "Main minus lasso"),
        ("main-0", "bart", "Main minus BART"),
        ("main-0", "dart", "Main minus DART"),
        ("main-0", "lassonet", "Main minus LassoNet"),
        ("main-0", "ablation", "Main minus ablation"),
        ("large", "main-0", "Large minus main"),
        ("main-0", "interim/main-0/36662", "Adapted minus 36,662 steps"),
        ("main-0", "paper/main-0/80000", "Adapted minus 80,000 steps"),
    ):
        hits = [
            a
            for a in contrasts
            if a["metric"] == "auprc"
            and a["study"] == "main"
            and a["group"] == "all"
            and a["method"] == name
            and a["reference"] == other
        ]
        if hits and hits[0]["lo"]:
            (a,) = hits
            rows.append(
                [
                    label,
                    a["pairs"],
                    f"{float(a['estimate']):+.4f}",
                    f"{float(a['lo']):+.4f}",
                    f"{float(a['hi']):+.4f}",
                ]
            )
    if rows:
        r.heading("AUPRC on identical main cases")
        r.table(
            ["Paired comparison", "Pairs", "Difference", "Lower 95%", "Upper 95%"],
            rows,
            [195, 65, 86, 82, 82],
            dy=17,
            accent=(2,),
        )
        r.note(
            "Each interval resamples paired datasets 2,000 times. The interval describes case variation conditional on the trained weights. The longer schedules can also differ in precision and hardware. The rows cannot isolate the effect of the update count alone."
        )


def validation(r):
    cloud = read(PANEL / "panel_summary.json")["colab"]
    local = read(BASE.parent / "verification/models-budget.json")["runs"]["main-0"]
    r.start(
        "Colab   /   Independent training",
        "A second fit on Colab",
        "The same reduced main model was trained from scratch on two devices. Each used seed 0 and the same simulation schedule. Both models were then evaluated on the same preselected cases.",
    )
    r.box(
        f"{cloud['total']:,} paired cases across nine studies",
        f"The {cloud['hardware']} completed {cloud['updates']:,} updates in {cloud['training_seconds'] / 60:.1f} training minutes. The local run took {local['last']['seconds'] / 60:.1f} minutes on a shared Mac. Each saw {cloud['tasks']:,} tasks and {cloud['cells']:,} input cells.",
    )
    r.heading("Training throughput on the allocated GPU")
    rows = []
    for t in cloud["windows"]:
        length = t["last"] - t["first"] + 1
        rows.append(
            [
                f"{t['first']:,}–{t['last']:,}",
                f"{t['tasks']:,}",
                f"{t['cells']:,}",
                f"{t['seconds'] / 60:.2f}",
                f"{t['seconds'] / length:.3f}",
            ]
        )
    r.table(
        ["Updates", "Tasks", "Input cells", "Minutes", "Seconds / update"],
        rows,
        [100, 83, 117, 86, 125],
        accent=(4,),
        dy=18,
    )
    r.note(
        "Log times cover optimizer updates. Account charges also include setup, evaluation, exports and idle time. The training rate can change as the curriculum allows wider tables."
    )
    r.heading("Results on the matched panel")
    studies = cloud["studies"]
    rows = []
    for key, title, metric in (
        ("main", "Main", "AUPRC"),
        ("low", "Low dimensional", "AUPRC"),
        ("support", "Support", "Exact recovery"),
        ("sweep", "Interaction sweep", "AUPRC"),
        ("calibration", "Calibration", "Calibration error"),
        ("known", "Real predictors", "AUPRC"),
        ("response", "Real responses", "RMSE"),
        ("prediction", "Prediction", "RMSE"),
        ("support_predict", "Support prediction", "RMSE / noise"),
    ):
        v = studies[key]
        rows.append(
            [
                title,
                metric,
                f"{v['matched']:,}",
                f"{v['local']:.4f}",
                f"{v['colab']:.4f}",
                f"{v['unchanged_selection'] / v['matched']:.1%}",
            ]
        )
    r.table(
        ["Study", "Outcome", "Pairs", "Mac", "Colab", "Same set"],
        rows,
        [111, 111, 59, 68, 68, 85],
        align=["left", "left", "right", "right", "right", "right"],
        accent=(4,),
        dy=18,
    )
    r.note(
        "RMSE summaries use geometric means. Same set is the fraction of cases with identical selections at the 0.5 threshold. Calibration pairs match by task ID and discrete metadata. "
        f"Of these, {cloud['calibration_metadata']['snr_differences']} signal-to-noise values differed by at most {cloud['calibration_metadata']['max_absolute_snr_delta']:.2g}. Other studies used data fingerprints with a separate check for roundoff."
    )
    r.note(
        f"Colab used {cloud['training_precision'].upper()} training and {cloud['inference_precision'].upper()} evaluation. The local run used BF16 on MLX. The hardware, precision and microbatch settings varied together. The two fits do not add a new random seed to the three-seed experiment."
    )


SEED_TITLES = {
    "auprc": "AUPRC",
    "exact": "Exact recovery",
    "C": "AUPRC on C",
    "exact_C800": "Exact on C, n = 800",
    "ece": "Calibration error",
}


def seed_rows():
    rows = []
    for a in table("training_seeds.csv"):
        ci = f"{float(a['case_lo']):.4f} to {float(a['case_hi']):.4f}" if a["case_lo"] else "—"
        rows.append(
            [
                SEED_TITLES[a["metric"]],
                f"{int(a['datasets']):,}",
                *(f"{float(a[k]):.4f}" for k in ("seed_0", "seed_1", "seed_2", "estimate", "seed_sd")),
                ci,
            ]
        )
    return rows


def stability(r):
    info = read(PANEL / "panel_summary.json")["seed_selection"]
    r.start(
        "Colab   /   Training seeds",
        "Do the fits select the same predictors?",
        "Table 11 varies the model initialization and training simulations while holding the evaluation cases fixed. Each adapted main fit ran for 4,000 updates with the same architecture.",
    )
    r.box(
        f"All three fits chose the same set on {info['agree']} of {info['datasets']} datasets",
        f"That count includes {info['all_empty']} cases where all three selected nothing. At least one fit recovered the exact support on {info['any_exact']} datasets. All three recovered it on {info['all_exact']}.",
    )
    r.heading("Results across training seeds")
    r.table(
        ["Outcome", "Cases", "Seed 0", "Seed 1", "Seed 2", "Mean", "SD", "Case interval"],
        seed_rows(),
        [112, 45, 52, 52, 52, 52, 47, 101],
        dy=19,
        accent=(5,),
    )
    r.note(
        "Cases count distinct datasets. SD is the sample standard deviation of the three scores. The 95% intervals keep the trained networks fixed and resample datasets within each setting 2,000 times. The three fits stay together in every resample. No such interval is shown for the pooled calibration metric."
    )
    for a in table("training_seeds.csv"):
        if a.get("upper_95_any_fit"):
            r.note(
                f"{SEED_TITLES[a['metric']]} had zero successes on {a['datasets']} independent datasets. Every resample repeats that zero. A separate one-sided 95% upper bound for the probability that at least one fit succeeds on a new dataset from this grid is {float(a['upper_95_any_fit']):.2%}."
            )
    r.heading("Where the smaller fit selects few variables")
    shapes = {}
    for item in table("panel_estimates.csv"):
        if item["study"] == "main" and item["method"] == "main-0" and item["group"].startswith("n="):
            shape = item["group"], item["cases"]
            shapes.setdefault(shape, {})[item["metric"]] = float(item["estimate"])
    r.table(
        ["Table size", "Cases", "AUPRC", "Power", "Mean FDP", "Empty", "Selected"],
        [
            [
                k,
                count,
                f"{a['auprc']:.4f}",
                f"{a['tpr']:.1%}",
                f"{a['fdp']:.1%}",
                f"{a['no_selection']:.1%}",
                f"{a['selected']:.2f}",
            ]
            for (k, count), a in shapes.items()
        ],
        [119, 49, 65, 59, 76, 61, 67],
        dy=18,
        accent=(5,),
    )
    r.note(
        "The breakdown uses seed 0 and all preselected main cases. Power is the fraction of active variables found. FDP is the fraction of selections that are false. Empty is the fraction of datasets with zero selections. Selected is the mean number of selected variables."
    )
    r.para(
        "An empty set earns zero FDP and zero power. Ranking quality can still be high when every probability falls below the selection threshold. For this reason the ranking and recovery results answer different questions."
    )


def count_section(row, field):
    expected = int(row[field + "_requested"])
    return f"{row[field + '_observed']} / {expected}" if expected else "—"


def section_rows():
    rows = table("adapted_coverage.csv")
    return [
        [
            ("Text" if a["section"] == "text" else f"{a['section'].title()} {a['number']}"),
            a["label"],
            *(count_section(a, k) for k in ("points", "uncertainty", "counts")),
        ]
        for a in rows
    ]


def coverage(r):
    r.start(
        "Colab   /   Results inventory",
        "Which results could be estimated?",
        "Each cell shows the number of estimates obtained against the number reported. A measured value can differ from the paper. The adapted comparison file includes the original and measured values, sample sizes and differences.",
    )
    rows = section_rows()
    r.table(
        ["Location", "Study", "Estimates", "Uncertainty", "Counts"],
        rows,
        [71, 190, 84, 85, 68],
        align=["left", "left", "right", "right", "right"],
        dy=17,
        accent=(2,),
    )
    r.note(
        "The estimates column counts point estimates, test results and stated limits. Uncertainty counts printed interval endpoints, standard errors and seed standard deviations separately. Counts are sample sizes and denominators. A dash means the reference has no items in that category. Table 14 specifies the training distribution."
    )
    weight = next(
        a for a in table("adapted_coverage.csv") if a["section"] == "table" and a["number"] == "6"
    )
    r.note(
        f"For Table 6, {weight['thresholds_outside_grid']} fitted detection thresholds lie outside the tested range. These are reported as limits. This leaves {weight['unavailable_bounds']} interval endpoints without a finite comparison. No curve is extended beyond its grid to fill these cells."
    )
    r.note(
        "Figures count plotted points and the corresponding error bars. The text row covers additional numerical claims, including hardware timings. Many of these reuse table results. The rows are not independent experiments."
    )


def add_pages(pages):
    pages.insert(1, plan)
    summary = read(PANEL / "panel_summary.json")
    if summary["contrasts"] and any(
        j["study"] == "main" and j["method"] == "main-0" and j["complete"] == "True"
        for j in table("panel_coverage.csv")
    ):
        pages.insert(2, results)
        if "colab" in summary:
            pages.insert(3, validation)
        if "seed_selection" in summary:
            pages.insert(4, stability)
        if (PANEL / "adapted_coverage.csv").is_file():
            pages.insert(5, coverage)
        from scripts import checkpoint_pages

        p = checkpoint_pages.PANELS
        if (p / "checkpoint_pairs.csv").is_file():
            additional = [checkpoint_pages.training, checkpoint_pages.other_studies]
            if (p / "full_main_contrasts.csv").is_file():
                additional.append(checkpoint_pages.full)
            if (p / "gp_schedules.csv").is_file() and any(
                a["profile"] == "budget" and a["method"] == "gp-25k"
                for a in checkpoint_pages.records("gp_schedules")
            ):
                additional.append(checkpoint_pages.gp_profiles)
            from scripts.omega_diagnostic import PAIRED_FILE

            manifest = read(p.parent / "record_manifest.json")
            panel_files = manifest.get("panels", {}).get("files", {})
            if {"main_designs.csv", "design_D_sensitivity.csv"} <= set(panel_files):
                additional.insert(3, checkpoint_pages.design_weights)
            if PAIRED_FILE in manifest.get("panels", {}).get("files", {}):
                additional.append(checkpoint_pages.compact_interactions)
            if "table9_estimates.csv" in manifest.get("panels", {}).get("files", {}):
                additional.append(checkpoint_pages.prediction_settings)
            pages[6:6] = additional
