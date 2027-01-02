"""Summarize the checked, portable results. No live logs or unpublished targets."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from selectpfn.report import write_csv


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def load(path):
    return json.loads(path.read_text())


def filehash(f):
    with f.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def summarize_metrics(items):
    by_metric = defaultdict(list)
    for r in items:
        if r["kind"] == "performance":
            by_metric[(int(r["table"]), r["row"], r["metric"])].append(r)
    result = []
    for key, rows in sorted(by_metric.items()):
        stats = {r["statistic"]: r for r in rows}
        if len(stats) != len(rows) or "estimate" not in stats:
            raise ValueError(f"Cannot identify estimate at {key}")
        complete = all(r["status"] in ("match", "different") for r in rows)
        matched = all(r["status"] == "match" for r in rows)
        r = stats["estimate"]
        result.append(
            dict(
                table=key[0],
                row=key[1],
                metric=key[2],
                published=r["published"],
                measured=r["measured"],
                display=r["display"],
                status=r["status"],
                entries=len(rows),
                statistics=" ".join(sorted(stats)),
                complete=complete,
                all_match=matched,
                mismatches=" ".join(sorted(k for k, t in stats.items() if t["status"] == "different")),
                unavailable=" ".join(
                    sorted(k for k, t in stats.items() if t["status"] not in ("match", "different"))
                ),
            )
        )
    return result


def agreement_by_schedule(items, name):
    """Separate numerical coincidence at print precision from a comparable experiment."""
    groups = defaultdict(list)
    for row in items:
        if row["kind"] == "performance":
            key = int(row["table"]), row["row"], row["metric"]
            groups[key].append(row)
    facts = []
    for key, rows in groups.items():
        (point,) = [r for r in rows if r["statistic"] == "estimate"]
        measured = [r["measured"] != "" and r["printed_match"] != "" for r in rows]
        if any(r["printed_match"] not in ("True", "False", "") for r in rows):
            raise ValueError("Invalid printed precision flag")
        facts.append(
            dict(
                table=key[0],
                observed=bool(point["measured"]),
                meets_point=point["printed_match"] == "True",
                observed_with_uncertainty=all(measured),
                meets_with_uncertainty=all(r["printed_match"] == "True" for r in rows),
                original_scale=all(r["status"] in ("match", "different") for r in rows),
                original_scale_match=all(r["status"] == "match" for r in rows),
            )
        )
    for table in ["all", *range(1, 21)]:
        rows = [r for r in facts if table == "all" or r["table"] == table]
        counts = {
            k: sum(r[k] for r in rows)
            for k in (
                "observed",
                "meets_point",
                "observed_with_uncertainty",
                "meets_with_uncertainty",
                "original_scale",
                "original_scale_match",
            )
        }
        if not (
            counts["original_scale_match"]
            <= counts["meets_with_uncertainty"]
            <= counts["meets_point"]
            <= counts["observed"]
            <= len(rows)
        ):
            raise ValueError("Inconsistent counts for a table comparison")
        yield dict(report=name, table=table, requested=len(rows), **counts)


def verified_runs(proof):
    best = {}

    def include(name, profile, spec, path):
        if not spec.get("schedule_verified"):
            return
        key = (profile, name)
        if key in best and best[key]["step"] >= spec["last"]["step"]:
            return
        best[key] = dict(
            profile=profile,
            model=name,
            **{k: spec["last"][k] for k in ("step", "tasks", "cells")},
            steps=spec["steps"],
            complete=spec["last"]["step"] == spec["steps"],
            proof=path.name,
        )

    for path in sorted(proof.glob("colab-*-paper-*.json")):
        row = load(path)
        include(row["name"], row["profile"], dict(**row, steps=row["config"]["steps"]), path)
    if (proof / "cuda_backups.csv").is_file():
        for backup in read(proof / "cuda_backups.csv"):
            key = backup["profile"], backup["run"]
            if key not in best or int(backup["backup_step"]) <= best[key]["step"]:
                continue
            path = proof / f"backup-{key[1]}-{key[0]}-{backup['backup_step']}.json"
            row = load(path)
            if (
                best[key]["step"] not in row["earlier_segments_verified"]
                or row["checkpoint_sha256"] != backup["checkpoint_sha256"]
                or row["manifest"]["sha256"]["latest.pt"] != row["checkpoint_sha256"]
            ):
                raise ValueError(f"Inconsistent intermediate backup {path}")
            include(key[1], key[0], dict(last=row, steps=best[key]["steps"], schedule_verified=True), path)
    for path in [
        proof / "models-short.json",
        proof / "models-budget.json",
        proof / "models-compact-gp.json",
        *sorted(proof.glob("studies-*.json")),
    ]:
        if not path.exists():
            continue
        row = load(path)
        if row.get("profile") not in ("paper", "short", "budget", "compact"):
            continue
        for name, v in row.get("runs", {}).items():
            include(name, row["profile"], v, path)
    return list(best.values())


def present(out):
    proof = out / "verification"
    report = out / "report"
    manifest = load(proof / "record_manifest.json")
    replay = load(proof / "replayed_records.json")
    if manifest["archive_sha256"] != replay["records_sha256"] or not replay["byte_identical"]:
        raise ValueError("Record archive is not the verified replay")
    for group in [manifest, *manifest["secondary"]]:
        for f, sha in group["report_sha256"].items():
            if filehash(out.parent / group["report"] / f) != sha:
                raise ValueError(f"Changed report or stale manifest {f}")
    ledger = read(report / "comparison.csv")
    cases = read(report / "jobs.csv")
    training = read(report / "training_plan.csv")
    expected = sum(int(r["expected"]) for r in cases)
    obtained = sum(int(r["records"]) for r in cases)
    if any(int(r["records"]) > int(r["expected"]) for r in cases):
        raise ValueError("Oversized experiment file")
    states = Counter(r["status"] for r in cases)
    metrics = summarize_metrics(ledger)
    write_csv(proof / "metric_groups.csv", metrics)
    ratings = [
        row
        for item in [manifest, *manifest["secondary"]]
        for row in agreement_by_schedule(
            read(out.parent / item["report"] / "comparison.csv"), item["report"]
        )
    ]
    write_csv(proof / "precision_by_schedule.csv", ratings)
    groups = Counter(r["status"] for r in metrics)
    complete = sum(r["complete"] for r in metrics)
    matched = sum(r["all_match"] for r in metrics)
    counts = Counter(r["status"] for r in ledger if r["kind"] == "count")
    performance = Counter(r["status"] for r in ledger if r["kind"] == "performance")
    models = verified_runs(proof)
    write_csv(proof / "verified_models.csv", models)
    by_name = {(m["profile"], m["model"]): m for m in models}
    lines = [
        "# SelectPFN reproduction status",
        "",
        "This snapshot compares independent runs with the numerical entries in arXiv 2610.21950v1. Each link points to a file in the reproduction package.",
        "",
        f"**{matched} of {len(metrics):,} reported estimates agree at printed precision along with every associated uncertainty statistic.** {complete} have a complete comparison. The table counts repeated estimates separately. Agreement after rounding does not prove that the underlying numbers or random draws are identical.",
        "",
        f"The [experiment checklist](../report/jobs.csv) contains {len(cases)} jobs. {states['complete']} are complete, {states['partial']} are partial and {states['missing']} have no records in the primary report. It includes {obtained:,} of {expected:,} planned records. A record is a method and case, a numerical check or a task. These counts include the 114,000 generator checks.",
        "",
        "## Comparison at three levels",
        "",
        "| Unit | Printed agreement | Different | Partial | Missing | Reduced | Total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in (
        ("Point estimates", groups),
        ("Performance entries including uncertainty", performance),
        ("Counts and denominators", counts),
    ):
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{c[k]:,}" for k in ("match", "different", "partial", "missing", "reduced"))
            + f" | {sum(c.values()):,} |"
        )
    lines += [
        "",
        "The [comparison](../report/index.html) shows individual differences. The [group audit](metric_groups.csv) counts an estimate as fully matching only when every printed interval endpoint, standard error or seed standard deviation for that estimate also matches.",
    ]
    if any(s["report"] == "output/budget/report" for s in manifest["secondary"]):
        from scripts.evidence_map import build

        aligned = build(
            {s["report"]: out.parent / s["report"] for s in (manifest, *manifest["secondary"])},
            out / "compare",
        )
        adapted = load(out / "budget/report/panel_summary.json")
        (precision,) = [x for x in ratings if x["report"] == "output/budget/report" and x["table"] == "all"]
        lines += [
            "",
            "## Agreement at the reduced budget",
            "",
            f"[Explore {aligned:,} entries across schedules](../compare/index.html) or use the "
            "[combined CSV](../compare/results.csv). This includes the table cells, plot coordinates "
            "and text comparisons. Plot endpoints have separate rows.",
            "",
            f"The reduced panel supplies {precision['observed']} of {precision['requested']} table estimates. "
            f"Of those, {precision['meets_point']} agree at the published precision or meet the printed inequality. "
            f"Among {precision['observed_with_uncertainty']} estimates with every associated uncertainty entry available, "
            f"{precision['meets_with_uncertainty']} satisfy every printed comparison. These counts include duplicated rows and comparisons on smaller samples.",
            "",
            "The [breakdown by table and training schedule](precision_by_schedule.csv) separates numerical agreement from full-scale agreement. Reports share control data and cannot be summed. Counts and the training distribution in Table 14 are excluded.",
        ]
        lines += [
            "",
            "## Reproduction under the compute limit",
            "",
            "The [budget notebook](../../docs/notebooks/SelectPFN_Budget.ipynb) keeps the original model dimensions, seeds, priors and maximum task sizes. Each run uses 5% of the updates and targets 16,000 feature cells per update. The case IDs were fixed before scoring. The [job ledger](../budget/report/panel_coverage.csv) records the evaluated subset, trained weights and arithmetic precision.",
            "",
            "| Adapted panel | Finished jobs | Planned jobs | Recorded cases | Planned cases |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, role in (("Neural models", "model"), ("Comparisons", "control")):
            item = adapted[role]
            lines.append(
                f"| {name} | {item['complete']} | {item['jobs']} | {item['observed']:,} | {item['planned']:,} |"
            )
        if "shared_numerics" in adapted:
            shared = adapted["shared_numerics"]
            total = sum(row["records"] for row in shared.values())
            lines += [
                "",
                f"Another {total:,} records from {len(shared)} full numerical checks appear in both reports. They are counted only once in the original experiment inventory.",
            ]
        if (proof / "table_companion.json").is_file():
            companion = load(proof / "table_companion.json")
            lines += [
                "",
                f"The [table and figure comparison](../pdf/SelectPFN-comparison.pdf) pairs published and measured results. It includes all 20 table layouts and {companion['plot_points']} of the 190 measured points requested across six figures. Missing values and thresholds beyond the test grid are marked separately.",
            ]
        if adapted.get("seed_metrics"):
            lines += [
                "",
                "The [training seed analysis](../budget/report/training_seeds.csv) counts datasets shared across fits once. It separates variability among the fits from the variation across simulation replicates.",
            ]
        lines += [
            "",
            "The [comparison with the paper](../budget/report/index.html) retains original denominators. Partial or reduced results can therefore be complete for the adapted panel. The first table above only counts the original schedules and sample sizes.",
        ]
        if adapted["estimates"]:
            lines += [
                "",
                "The [panel estimates](../budget/report/panel_estimates.csv) include sample sizes and uncertainty where applicable.",
            ]
        if adapted["contrasts"]:
            lines += [
                "",
                "The [paired contrasts](../budget/report/paired_effects.csv) use shared cases only. The first method is the numerator of each ratio or the minuend of each difference. The descriptive intervals resample datasets and omit variation across training runs.",
            ]
    if any(s["report"] == "output/extended" for s in manifest["secondary"]):
        extra_jobs = [j for j in read(out / "extended/jobs.csv") if j["stage"] == "evaluate"]
        completed = [j for j in extra_jobs if int(j["records"]) == int(j["expected"])]
        n_rows = sum(int(j["records"]) for j in completed)
        lines += [
            "",
            "## Testing the reduced models on all replicates",
            "",
            f"The [expanded evaluation](../extended/index.html) includes {len(completed)} of {len(extra_jobs)} neural evaluations at the paper’s original sample counts, covering {n_rows:,} model–case pairs. The weights still come from reduced training. The sign check already has its full sample in the balanced panel when available.",
            "",
            "The [sample-size check](panels/extended_results.csv) separates the initial observations from the added replicates. Both groups use identical model weights. The expanded sample includes the initial observations, so adding both counts would overstate the number of experiments. The comparison methods have their own sample counts.",
        ]
        if "checkpoint_pairs.csv" in (manifest.get("panels") or {}).get("files", {}):
            lines += [
                "",
                "## Checkpoints with matching inputs",
                "",
                "The [checkpoint comparison](panels/checkpoint_pairs.csv) holds local inference settings and balanced cases fixed. It includes contrasts with the separate 4,000-update seed-zero fit and adjacent checkpoints from the original training run. [Evaluation inputs](panels/checkpoint_cases.csv) give sample counts, simulated training volume and weight hashes.",
            ]
            if "full_main_contrasts.csv" in manifest["panels"]["files"]:
                lines += [
                    "",
                    "The [7,200-case main comparison](panels/full_main_grid.csv) shows the first 720, the additional 6,480 and the combined estimate for each method. [Paired intervals](panels/full_main_contrasts.csv) condition on the trained models.",
                ]
            if "full_main_blocks.csv" in manifest["panels"]["files"]:
                lines += [
                    "",
                    "The [ten disjoint main panels](panels/full_main_blocks.csv) each contain five replicates "
                    "per setting. They show variation across equal-sized samples with the same fitted models. "
                    "For paired rows the sign refers to the first method minus the second.",
                ]
    if any(s["report"] == "output/interim" for s in manifest["secondary"]):
        lines += [
            "",
            "## Evaluation before the last training step",
            "",
            "The [intermediate evaluation](../interim/index.html) uses the 36,662-step version of the main model trained with full-size batches. Its [grid summary](interim.csv) shows coverage by study and design. These scores stay outside the primary counts because the training plan requires 80,000 steps.",
            "",
            "Only rows with the full evaluation sample appear below. The [intermediate comparison](../interim/comparison.csv) also reports partial results and the uncertainty estimates.",
            "",
            "| Table | Study | Metric | Cases | Published | Step 36,662 |",
            "|---:|---|---|---:|---:|---:|",
        ]
        interim = {
            (int(row["table"]), row["metric"]): row
            for row in read(out / "interim" / "comparison.csv")
            if row["row"] == "main-0" and row["statistic"] == "estimate"
        }
        samples = {
            row["study"]: row for row in read(out / "interim" / "jobs.csv") if row["method"] == "main-0"
        }
        for t, study, title, metric, label in (
            (1, "main", "Main", "auprc", "Average precision"),
            (1, "main", "Main", "fdp", "False discovery proportion"),
            (3, "low", "Low dimensions", "auprc", "Average precision"),
            (6, "sweep", "Interaction", "t50_34", "50% detection threshold"),
            (8, "calibration", "Calibration", "ece", "Expected calibration error"),
            (8, "calibration", "Calibration", "auprc", "Average precision"),
            (9, "prediction", "Prediction", "bma_tab", "RMSE ratio to TabPFN"),
            (12, "known", "Known support", "auprc", "Average precision"),
            (13, "response", "Real response", "tab_ratio", "RMSE ratio to TabPFN"),
        ):
            row, sample = interim[t, metric], samples[study]
            if sample["records"] != sample["expected"] or not row["measured"]:
                continue
            if row["status"] != "reduced" or sample["observed_step"] != "36662":
                raise ValueError("Unexpected intermediate evaluation state")
            if row["available"] != row["expected"]:
                continue
            lines.append(
                f"| {t} | {title} | {label} | {int(sample['records']):,} | "
                f"{row['published']} | {row['display']} |"
            )
        if samples["calibration"]["records"] == "10000":
            lines += [
                "",
                "The [calibration audit](intermediate_calibration.json) recomputes the scores "
                "directly from the held-out probabilities. The [binning check](intermediate_calibration_bins.csv) "
                "varies the number of bins and the order of tied predictions.",
            ]
    lines += [
        "",
        "## Verified training checkpoints",
        "",
        "The columns give restored updates and scheduled updates. A dash means no checked export for that schedule. The [earlier pilot](../short/index.html) capped the size of training datasets at 400 rows and 100 predictors.",
        "",
        "| Run | Paper schedule | Budget schedule | Earlier pilot | Verified evidence |",
        "|---|---:|---:|---:|---|",
    ]
    for job in training:
        name = job["model_run"]

        def label(profile):
            d = by_name.get((profile, name))
            return f"{d['step']:,} / {d['steps']:,}" if d else "—"

        links = " · ".join(
            f"[{k}]({by_name[k, name]['proof']})"
            for k in ("paper", "budget", "short")
            if (k, name) in by_name
        )
        lines.append(f"| {name} | {label('paper')} | {label('budget')} | {label('short')} | {links} |")
    if ("compact", "gp") in by_name:
        saved = by_name["compact", "gp"]
        lines += [
            "",
            f"The [additional GP experiment]({saved['proof']}) has a checked checkpoint at "
            f"{saved['step']:,} of {saved['steps']:,} updates. It keeps the paper’s update counts "
            "and reduces the target batch size to 16,000 input cells. The results are separate "
            "from the 44 adapted evaluations.",
        ]
    transfer = proof / "continuation-transfer.json"
    if transfer.exists():
        saved = load(transfer)
        if saved["full_schedule"] or saved["prefix"]["step"] != 48067 or saved["target_cells"] != 16000:
            raise ValueError("Unexpected continuation archive")
        lines += [
            "",
            "## Continuing the main run with smaller batches",
            "",
            f"The [verified transfer](continuation-transfer.json) contains {saved['step']:,} of 80,000 "
            f"updates, {saved['tasks']:,} simulated tasks and {saved['cells']:,} input cells. "
            "The first 48,067 steps used the original batch target. Subsequent steps used a target "
            "of 16,000 cells. This optional continuation keeps the original optimizer and learning-rate schedule. "
            "It is excluded from the original and adapted totals.",
            "",
            "Use the [optional Colab notebook](../colab/SelectPFN_Continue.ipynb) with its matching "
            "checkpoint file. Preview mode runs on a CPU.",
        ]
    if "gp_schedule_pairs.csv" in manifest.get("panels", {}).get("files", {}):
        lines += [
            "",
            "The [GP comparison](panels/gp_schedules.csv) and [paired intervals](panels/gp_schedule_pairs.csv) "
            "include completed milestones only. An empty predicted mask can coincide with an empty exact median model.",
        ]
    lines += [
        "",
        "The [training plan](../report/training_plan.csv) covers all schedules. The [training log](cuda_log.csv) gives per-interval model losses and cumulative counts for archived Colab training. The [model inventory](verified_models.csv) only includes verified exports.",
        "",
        "## Exact agreement by metric",
        "",
        "| Table | Row | Quantity | Published | Recomputed | Entries |",
        "|---:|---|---|---:|---:|---:|",
    ]

    def safe(x):
        return str(x).replace("|", "\\|")

    for r in metrics:
        if r["all_match"]:
            lines.append(
                "| "
                + " | ".join(
                    safe(r[k]) for k in ("table", "row", "metric", "published", "display", "entries")
                )
                + " |"
            )
    lines += [
        "",
        "## Coverage by table",
        "",
        "| Table | All estimates | Complete | All statistics agree | Point estimates agree |",
        "|---:|---:|---:|---:|---:|",
    ]
    for t in sorted(set(r["table"] for r in metrics)):
        subset = [r for r in metrics if r["table"] == t]
        lines.append(
            f"| {t} | {len(subset)} | {sum(r['complete'] for r in subset)} | {sum(r['all_match'] for r in subset)} | {sum(r['status'] == 'match' for r in subset)} |"
        )
    lines += [
        "",
        "Table 14 specifies the task distribution. Its constants define the experiment and are not performance estimates.",
        "",
        "## Replay",
        "",
        f"The [manifest](record_manifest.json) identifies the raw record archive by SHA-256 `{manifest['archive_sha256']}`. The [replay check](replayed_records.json) verifies the regenerated comparisons. The [methods](../../METHODOLOGY.md) identify missing inputs and documented assumptions. The paper's original seed hash and design D weights remain unresolved.",
        "",
    ]
    (proof / "REPRODUCTION.md").write_text("\n".join(lines))
    return dict(
        records=obtained,
        jobs=dict(states),
        metrics=len(metrics),
        complete=complete,
        all_match=matched,
        points=groups["match"],
    )


if __name__ == "__main__":
    print(present(Path("output")))
