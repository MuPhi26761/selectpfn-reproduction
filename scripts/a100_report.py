"""Build the GPU benchmark report from verified measurements."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts import a100_audit, a100_benchmark, a100_recovery

# Keep the separate HTML dashboard in its original locale.
NAMES = {
    "auto": "PyTorch automatique",
    "cache": "Conservation de davantage d’activations",
    "flash": "FlashAttention sans masque",
    "efficient_short": "Attention économe si longueur ≤ 64",
    "native_ln": "LayerNorm sans promotion automatique",
    "wide": "Micro-lot plafonné à 520 000",
    "no_slice": "Suppression d’une copie du contexte",
    "compiled_mlp": "Compilation du MLP",
}


def name(code, device="A100"):
    label = " + ".join(NAMES[key] for key in code.split("+"))
    return label.replace("520 000", "225 000") if device == "T4" else label


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def percent(value, d=1):
    return num(100 * value, d) + " %"


REPORT_NAMES = {
    "auto": "Automatic PyTorch settings",
    "cache": "Retain more activations",
    "flash": "FlashAttention without a mask",
    "efficient_short": "Memory-efficient attention for sequences of length ≤ 64",
    "native_ln": "LayerNorm without automatic promotion",
    "wide": "Microbatch cap of 520,000 cells",
    "no_slice": "Skip one context copy",
    "compiled_mlp": "Compile the MLP",
}


def report_name(code, device="A100"):
    label = " + ".join(REPORT_NAMES[key] for key in code.split("+"))
    return label.replace("520,000", "225,000") if device == "T4" else label


def report_num(x, d=0):
    return f"{x:,.{d}f}"


def report_percent(value, d=1):
    return report_num(100 * value, d) + "%"


def pool(trials, selection):
    chosen = [x for x in trials if all(x[k] == selection[k] for k in ("variant", "workers", "prefetch"))]
    if not chosen or len({x["stop"] for x in chosen}) != len(chosen):
        raise ValueError("Missing or duplicate condition")
    total = sum(x["measured_steps"] for x in chosen)
    duration = sum(x["steady_s"] for x in chosen)
    wait = sum(x["wait_s"] * x["measured_steps"] for x in chosen)
    return dict(
        measured=total,
        steps_h=3600 * total / duration,
        s_step=duration / total,
        wait=wait / duration,
        peak=max(t["peak_gb"] for t in chosen),
        n=len(chosen),
        passed=all(t["pass"] for t in chosen),
        delta=max(t["delta_ratio"] for t in chosen),
        selection=max(t["max_loss_diff"]["selection_bce"] for t in chosen),
        prediction=max(t["max_loss_diff"]["prediction_nll"] for t in chosen),
    )


def _input_summary(data, evidence):
    """Verify the paired inputs before rendering either report."""
    from scripts.input_parity import combine

    rows = data["batches_detail"]
    if (
        not evidence
        or data["benchmark_sha256"] != evidence["benchmark_sha256"]
        or len(rows) != evidence["paired_input_hashes"]
        or len({r["step"] for r in rows}) != len(rows)
        or sum(r["identical"] for r in rows) != evidence["local_byte_matches"]
        or sum(r["tasks"] for r in rows) != data["tasks"]
        or combine(rows) != data["summary"]
    ):
        raise ValueError("Input comparison differs from the paired experiment")
    if {r["step"] - 1 for r in rows} != set(
        a100_benchmark.PHASE2 + a100_benchmark.PHASE3 + a100_benchmark.STRESS
    ):
        raise ValueError("Input comparison used another schedule")
    stats = data["summary"]
    lab = stats["labels"]
    masks = sum(stats[k]["values_differ"] for k in ("forced_mask", "sample_flag", "uniform_1", "uniform_2"))
    return stats, lab, masks


def input_note(data, evidence):
    stats, lab, masks = _input_summary(data, evidence)
    details = []
    for k, label in (("features", "variables explicatives"), ("responses", "réponses")):
        r = stats[k]
        if r["bits_differ"] == 0:
            details.append(f"Les {num(r['size'])} valeurs des {label} sont identiques à l’octet près.")
            continue
        peak = f"{r['max_abs']:.3g}".replace(".", ",")
        details.append(
            f"Pour les {label}, {num(r['values_differ'])} valeurs sur {num(r['size'])} diffèrent "
            f"avec un écart absolu maximal de {peak}."
        )
    labels = (
        f"Les étiquettes de pertinence coïncident pour les {num(lab['size'])} variables."
        if not lab["values_differ"]
        else f"La pertinence diffère pour {num(lab['values_differ'])} des {num(lab['size'])} variables."
    )
    subsets = (
        "Les masques imposés et les tirages de sous-ensembles coïncident."
        if not masks
        else f"Les masques imposés et les tirages de sous-ensembles présentent {num(masks)} différences."
    )
    return " ".join(
        [f"Comparaison Mac et Colab sur {num(data['tasks'])} tâches simulées.", labels, subsets, *details]
    )


def report_input_note(data, evidence):
    stats, lab, masks = _input_summary(data, evidence)
    details = []
    for k, label in (("features", "predictors"), ("responses", "responses")):
        r = stats[k]
        if r["bits_differ"] == 0:
            details.append(f"All {report_num(r['size'])} values for the {label} match byte for byte.")
            continue
        peak = f"{r['max_abs']:.3g}"
        details.append(
            f"For the {label}, {report_num(r['values_differ'])} of {report_num(r['size'])} values differ. The largest "
            f"absolute difference is {peak}."
        )
    labels = (
        f"Relevance labels agree for all {report_num(lab['size'])} variables."
        if not lab["values_differ"]
        else f"Relevance labels differ for {report_num(lab['values_differ'])} of {report_num(lab['size'])} variables."
    )
    subsets = (
        "The forced masks and subset draws agree."
        if not masks
        else f"The forced masks and subset draws differ in {report_num(masks)} entries."
    )
    return " ".join(
        [
            f"I compared the Mac and Colab inputs for {report_num(data['tasks'])} simulated tasks.",
            labels,
            subsets,
            *details,
        ]
    )


def render(evidence, inputs, budget, schedule, completed, parity=None):
    sections = []
    add = sections.append
    target = a100_recovery.device(evidence["gpu"]) if evidence else "GPU"
    probe, validation = a100_recovery.filenames(target)
    precision = "FP16 with gradient scaling" if target == "T4" else "BF16"
    add(f"# SelectPFN on {target}")
    if not evidence:
        add("**GPU measurements pending.** I have not yet measured a speedup for this restart.")
    elif "flow" not in evidence:
        add("**Operation benchmarks complete.** Validation with data loading is still pending.")
    else:
        pick = evidence["flow"]["selected"]
        gain = pick["speedup"]
        if gain > 1:
            add(
                f"**Throughput increased by {report_percent(gain - 1)}** across the two validation windows "
                "combined. This reduced the time for the same number of updates in those windows by "
                f"{report_percent(1 - 1 / gain)}."
            )
        else:
            add(
                "**I kept the reference settings.** None of the other configurations met all the "
                "end-to-end speed and numerical criteria."
            )
        add(
            f"For the main model, I selected “{report_name(pick['variant'], target)}” with {pick['workers']} "
            f"data loading workers and up to {pick['prefetch']} prefetched batches per worker."
        )
    add("## Protocol and checks")
    add(
        "I resumed the main model from the verified checkpoint at 48,067 steps, including the AdamW state "
        f"and learning rate schedule. The reference uses PyTorch, {precision} mixed precision, fused "
        "AdamW, five workers and two prefetched batches per worker. The model has six layers and a width "
        "of 128. It targets 350,000 cells per update, with online table generation, model subsampling and "
        "gradient clipping at 1. The microbatch cap changes only how the work within an update is split. "
        "I followed the training section of [SelectPFN, version 1](https://arxiv.org/abs/2610.21950v1)."
    )
    add(
        "Steps 1 to 36,662 used an A100 with BF16. Steps 36,663 to 48,067 used a T4 with FP16. I started "
        "each benchmark from the same checkpoint and discarded the trial updates. The model with batches "
        "of 16,000 cells is a separate experiment."
    )
    add(
        f"The {report_num(len(inputs))} paired batches contain "
        f"{report_num(sum(r['dimensions'][0] for r in inputs.values()))} tasks and "
        f"{report_num(sum(r['cells'] for r in inputs.values()))} cells. Each of two timed passes in opposite "
        "orders used 12 batches from the second phase and 24 from the third. Twelve independent numerical "
        "checks included four high-dimensional cases. The maximum absolute differences allowed for the "
        "selection and prediction losses were 0.001 and 0.005, respectively. Relative differences could "
        "reach at most 2.5% for gradients and 5% for the update, with no mask changes."
    )
    if target == "T4":
        add(
            "On the T4, the reference cap is 147,000 cells per microbatch. The larger variant targets "
            "225,000. AdamW updates the weights after all gradients for the batch have accumulated."
        )
    else:
        add(
            "At a cap of 380,000 cells, [983 of the remaining 31,933 updates](partitions.json) require "
            "multiple microbatches, or 3.08%. Before the trials, I used table dimensions alone to select "
            "batches that included one such split among 36 timed batches and two among four "
            "high-dimensional cases. These few cases let me check the code but limit the precision of the "
            "estimated gain from splitting alone."
        )
    if evidence:
        gpu = evidence["gpu"]
        repeat = evidence["reference_repeat"]
        add(
            f"The {gpu['name']} GPU has {report_num(gpu['memory_gb'], 1)} GB of memory. I used PyTorch "
            f"{gpu['torch']} and CUDA {gpu['cuda']}. The repeated reference check "
            f"{'meets' if repeat['accepted'] else 'exceeds'} the numerical thresholds. The variants "
            f"share {evidence['paired_input_hashes']} batch hashes on this machine. Regenerating the "
            f"inputs on the Mac reproduced {evidence['local_byte_matches']} batches byte for byte. The "
            "hashes cover only data generated for this reproduction."
        )
        if parity:
            add(
                report_input_note(parity, evidence) + " [Details by batch and component](input-parity.json)"
            )
        add("## Time per update")
        add(
            "I timed tensor transfers, the forward and backward passes, gradient computation and AdamW. I "
            "excluded CPU task generation. Relative throughput is the reference time divided by the "
            "variant time for the same batches. The 95% bounds come from 5,000 paired bootstrap resamples "
            "of the 36 batches, keeping the two passes together. They do not measure variation across "
            "machines."
        )
        table = [
            "| Variant | Steps/h | Relative throughput | 95% bounds | Peak GB | Mask changes¹ | Numerical criteria met |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in evidence["rows"]:
            label = report_name(r["option"], target)
            if r["status"] != "checked":
                table.append(f"| {label} | — | — | — | — | — | Incomplete trial |")
                continue
            table.append(
                f"| {label} | {report_num(r['rate'])} | ×{report_num(r['speedup'], 3)} | {report_num(r['low'], 3)} – {report_num(r['high'], 3)} | "
                f"{report_num(r['peak_gb'], 2)} | {report_num(r['mask_changes'])} | {'Yes' if r['eligible'] else 'No'} |"
            )
        add("\n".join(table))
        add(
            "¹ Maximum number of decisions per batch that differ from the reference. Selection also "
            "requires an overall gain of at least 3%, a gain on each pass, no slowdown in the third "
            "phase, at most a 5% slowdown in the second phase and peak usage below 90% of GPU memory. I "
            f"selected “{report_name(evidence['candidate'], target)}” for validation."
        )
        if "flow" in evidence:
            add("## Training with data loading")
            add(
                "The two windows measured 48 and 64 updates, each after 13 warm-up steps. Both started "
                "from copies of the same model at step 48,067. I checked the counters, learning rates and "
                "batch order. Adopting a change requires an overall gain of at least 2.5% and a gain in "
                "both windows. Loss differences must stay below 0.002 and 0.01. The final distance from "
                "the reference weights must be at most 8% of the distance the reference weights traveled."
            )
            flow = evidence["flow"]
            keys = ("variant", "workers", "prefetch")
            choices = list(dict.fromkeys(tuple(t[k] for k in keys) for t in flow["trials"]))
            table = [
                "| Variant | Workers | Prefetch per worker | Steps/h | Time waiting for data | Relative "
                "weight difference | Both windows passed |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for condition in choices:
                selection = dict(zip(keys, condition, strict=True))
                stats = pool(flow["trials"], selection)
                label = report_name(selection["variant"], target)
                if all(pick[k] == v for k, v in selection.items()):
                    label = f"**{label}**"
                table.append(
                    f"| {label} | {condition[1]} | {condition[2]} | {report_num(stats['steps_h'])} | "
                    f"{report_percent(stats['wait'])} | {report_percent(stats['delta'], 3)} | "
                    f"{'Yes' if stats['n'] == 2 and stats['passed'] else 'No'} |"
                )
            add("\n".join(table))
            add(
                "These end-to-end measurements cover the second phase. The cost per step may change from "
                "step 53,335, when tables can have up to 500 columns. Isolated third-phase batches cannot "
                "establish throughput over the training run."
            )
    add("## Verified progress and budget")
    last = completed["last"]
    left = schedule[80000]
    add(
        f"I verified **{report_num(last['step'])} / 80,000 steps** in the export, covering {report_num(last['tasks'])} "
        f"tasks and {report_num(last['cells'])} cells. The deterministic schedule projects "
        f"{report_num(left['predicted_tasks'])} tasks and {report_num(left['predicted_cells'])} cells by the end of "
        "80,000 steps. These projections use only table dimensions."
    )
    if last["step"] > 48067:
        duration = last["seconds"] - float(schedule[48067]["seconds"])
        n = last["step"] - 48067
        add(
            f"The {report_num(n)} additional steps in the export took {report_num(duration / 3600, 2)} hours of "
            f"measured training time, or {report_num(n * 3600 / duration)} steps/h including data loading "
            "delays. The compute unit ledger also accounts for time connected outside training."
        )
    add(
        f"On {budget['through'][:10]} at {budget['through'][11:19]} UTC, I estimated that "
        f"{report_num(budget['remaining_before_reserve'], 2)} units remained under the cumulative cap of "
        f"{report_num(budget['cap'])} units. Setting aside a reserve of {report_num(budget['reserve'])} units left "
        f"{report_num(budget['available_after_reserve'], 2)} units available. I used the more conservative of "
        "two estimates, one based on connection time and the other on balance changes adjusted for the "
        "subscription change."
    )
    add("## Verification files")
    links = [
        "[Regenerated batches](../a100-local-inputs.json)",
        "[Schedule](../stream_check.csv)",
        "[Budget](allowance.json)",
    ]
    if evidence:
        links.extend(
            [
                "[Timings and differences](measures.csv)",
                "[Analysis](audit.json)",
                f"[Raw measurements]({probe})",
            ]
        )
        if "flow" in evidence:
            links.extend(["[Configuration validation](pipeline.csv)", f"[Trial logs]({validation})"])
    add(" · ".join(links))
    return "\n\n".join(sections) + "\n"


def report(output):
    root = output / "verification"
    dest = root / "a100"
    dest.mkdir(exist_ok=True, parents=True)
    read = a100_recovery.read
    data = read(root / "a100-local-inputs.json")
    checked = None
    if (dest / "audit.json").exists():
        checked = read(dest / "audit.json")
        probe, final = a100_recovery.filenames(a100_recovery.device(checked["gpu"]))
        pair = dest / probe
        a100_audit.match_sha(pair, checked["benchmark_sha256"])
        if "flow" in checked:
            valid = dest / final
            a100_audit.match_sha(valid, checked["flow"]["validation_sha256"])
            if a100_audit.end_to_end(valid, pair) != checked["flow"]:
                raise ValueError("Validation differs")
        if "variants" not in read(pair) or read(pair)["limits"] != a100_benchmark.THRESHOLDS:
            raise ValueError("Unexpected measurement format")
    with (root / "stream_check.csv").open() as stream:
        schedule = {
            int(r["step"]): {k: int(r[k]) for k in ("predicted_tasks", "predicted_cells")}
            for r in csv.DictReader(stream)
        }
    schedule[48067] = {"seconds": read(root / "colab-main-0-paper-48067.json")["last"]["seconds"]}
    latest = max(root.glob("colab-main-0-paper-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    completed = read(latest)
    if not completed["schedule_verified"]:
        raise ValueError("Schedule not verified")
    if completed["last"]["step"] > 48067:
        if not checked or "flow" not in checked:
            raise ValueError("No GPU validation for the new work")
        a100_recovery.verify_history(
            read(root / "colab-main-0-paper-48067.json"),
            completed,
            checked["flow"]["selected"],
            checked["gpu"],
        )
    ledger = root / "budget_usage.json"
    overview = dest / "allowance.json"
    if ledger.exists():
        total = read(ledger)
        keys = (
            "through",
            "cap",
            "reserve",
            "released_sessions",
            "active_at_observation",
            "unreconciled_display",
            "connected_time_units",
            "remaining_before_reserve",
            "available_after_reserve",
        )
        overview.write_text(json.dumps({k: total[k] for k in keys}, indent=2) + "\n")
    parity = dest / "input-parity.json"
    content = render(
        checked,
        data["inputs"],
        read(overview),
        schedule,
        completed,
        read(parity) if parity.is_file() else None,
    )
    path = dest / "README.md"
    path.write_text(content)
    print(path, completed["last"]["step"], "tested" if checked else "pending")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("output"))
    report(cli.parse_args().output)
