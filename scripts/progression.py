"""Paired checkpoint assessment. This small panel never enters the main comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap, paired

METRICS = "auprc auroc tpr fdp exact selected".split()


def compare_panel(root, name="main-0"):
    eligible = {c.key for c in grid("low", 1)}
    states = []
    for path in root.glob(f"step-*/low/{name}.jsonl"):
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        rows = list(parts(path))
        if len(rows) < len(eligible):
            continue
        if len(rows) != len(eligible) or {r["key"] for r in rows} != eligible:
            raise ValueError(f"{path} does not cover the fixed panel")
        assert meta["precision"] == "fp32" and meta["device"] == "cpu"
        assert all(r["step"] == meta["step"] and r["model"] == meta["sha256"][:16] for r in rows)
        states.append((meta, rows))
    states.sort(key=lambda t: t[0]["step"])
    measured = []
    groupwise = []
    if not states:
        return [], []
    first, baseline = states[0]
    for meta, rows in states:
        assert meta["config"] == first["config"]
        matches = list(paired(rows, baseline))
        assert len(matches) == len(eligible)
        for group in ("all", "A", "B", "C", "D"):
            subset = [(a, b) for a, b in matches if group == "all" or a["design"] == group]
            for metric in METRICS:
                x = np.array([a[metric] for a, b in subset])
                y = np.array([b[metric] for a, b in subset])
                stats = bootstrap(x - y, ("pilot", "progress", group, metric))
                entry = dict(
                    step=meta["step"],
                    tasks=meta["tasks"],
                    cells=meta["cells"],
                    panel=group,
                    n=len(x),
                    metric=metric,
                    mean=float(x.mean()),
                    start=first["step"],
                    change=stats["estimate"],
                    lower=stats["lo"],
                    upper=stats["hi"],
                    sha256=meta["sha256"],
                )
                (measured if group == "all" else groupwise).append(entry)
    return measured, groupwise


def curve(history, records, path, title="Compact training"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#115872", "#b94e24", "#22765d"]
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.8))

    def style(a, col, name, xs, ys, discrete=False):
        a.set_axisbelow(True)
        a.grid(axis="y", color="#d5dde1", linewidth=0.65)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color("#a9b5b8")
        a.tick_params(labelsize=8, colors="#425466", length=0, pad=6)
        a.set_title(name, loc="left", fontsize=11, color="#142c3c", weight="bold", pad=12)
        a.set_xlabel("Optimizer updates (thousands)", fontsize=8, color="#425466", labelpad=7)
        x = np.array(xs) / 1000.0
        if discrete:
            a.plot(x, ys, marker="o", ms=5, color=col, lw=1.5)
            if len(ys) < 8:
                for i, (xx, yy) in enumerate(zip(x, ys)):
                    a.annotate(
                        f"{yy:.3f}",
                        (xx, yy),
                        xytext=(0, (7 if i % 2 == 0 else -14)),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=col,
                    )
            a.margins(x=0.12, y=0.38)
        else:
            a.plot(x, ys, color=col, lw=0.6, alpha=0.27)
            trend = np.array([np.mean(ys[max(0, i - 9) : i + 1]) for i in range(len(ys))])
            a.plot(x, trend, color=col, lw=1.75)
            for boundary in (80 / 3, 160 / 3):
                if x[-1] > boundary:
                    a.axvline(boundary, ls="--", color="#84929b", lw=0.8)

    steps = [r["step"] for r in history]
    style(ax[0], colors[0], "Selection cross-entropy", steps, [r["selection_bce"] for r in history])
    style(ax[1], colors[1], "Predictive log loss", steps, [r["prediction_nll"] for r in history])
    observations = [r for r in records if r["metric"] == "auprc"]
    style(
        ax[2],
        colors[2],
        "48-case AUPRC",
        [r["step"] for r in observations],
        [r["mean"] for r in observations],
        True,
    )
    fig.subplots_adjust(left=0.052, right=0.977, top=0.81, bottom=0.255, wspace=0.31)
    fig.text(
        0.052,
        0.04,
        title
        + " · Thin lines show logged losses. Thick lines average up to ten entries. Each point uses the same held-out cases.",
        fontsize=8.6,
        color="#425466",
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("pilot"))
    parser.add_argument("--model", type=Path, default=Path("checkpoints/apple/main-0"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((args.model / "config.json").read_text())
    records, by_design = compare_panel(args.root, cfg["name"])
    if not records:
        raise SystemExit("No complete checkpoint panel")
    write_csv(args.out / "progress.csv", records)
    write_csv(args.out / "progress_by_design.csv", by_design)
    history = list(parts(args.model / "training.jsonl"))
    assert all(a["step"] < b["step"] for a, b in zip(history, history[1:]))
    write_csv(args.out / "training.csv", history)
    title = (
        "Paper schedule"
        if cfg["cells"] == 350000
        else "Compact training"
        if cfg["cells"] == 16000
        else "Short training"
    )
    curve(history, records, args.out / "progress.png", title)
    for row in records[-len(METRICS) :]:
        print(row["step"], row["metric"], *(f"{row[k]:.5g}" for k in ("mean", "change", "lower", "upper")))


if __name__ == "__main__":
    main()
