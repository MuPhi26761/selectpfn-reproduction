"""Six diagnostic figures comparing the new estimates and v1 vector coordinates."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from .aggregate import mean

INK = "#153747"
MUTED = "#526773"
NEW = "#086c60"
PAPER = "#a35732"
COLORS = [NEW, "#295eaa", "#aa5929", "#866892", "#477941", "#9b4056"]
NAMES = {
    "main-0": "SelectPFN",
    "large": "SelectPFN-L",
    "ablation": "Ablation",
    "tab_perm": "TabPFN permutation",
    "dart": "DART",
    "hsic": "HSIC-Lasso",
    "lasso": "Lasso",
    "knockoff": "SelectPFN",
    "rf": "Random forest",
}


def plot(data, reference, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = out / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    with (reference / "markers.csv").open(newline="") as fp:
        for record in csv.DictReader(fp):
            for k in ("x", "y", "lo", "hi"):
                if not record[k]:
                    record[k] = None
                elif k != "x" or record["figure"] != "1":
                    record[k] = float(record[k])
            records.append(record)

    def marks(no, panel="main", series=None):
        return [
            r
            for r in records
            if r["figure"] == str(no) and r["panel"] == panel and (series is None or r["series"] == series)
        ]

    def val(t, r, k, stat="estimate"):
        return data.entries.get((t, r, k, stat), {}).get("measured")

    def title(no, name, ncols=1, h=4.8):
        fig, a = plt.subplots(1, ncols, figsize=(11, h), squeeze=False)
        axes = a[0]
        fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.25)
        fig.text(0.022, 0.94, f"{no:02d}", color=NEW, fontsize=15, weight="bold", va="center")
        fig.text(0.079, 0.94, name, color=INK, fontsize=15, weight="bold", va="center")
        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for s in ("bottom", "left"):
                ax.spines[s].set_color("#acbdc4")
            ax.tick_params(colors=MUTED, length=3, labelsize=9)
            ax.grid(axis="y", color="#e1e9ec", linewidth=0.7)
            ax.set_axisbelow(True)
        return fig, axes

    def save(fig, no, has_data, description=""):
        info = "New measurements use solid marks" if has_data else "No independent measurements yet"
        fig.text(
            0.079,
            0.853,
            info + "   /   Open marks show digitized points from the paper.",
            fontsize=10,
            color=MUTED,
        )
        fig.text(0.085, 0.035, description, fontsize=9, color=MUTED)
        fig.savefig(folder / f"figure-{no}.svg", metadata={"Date": None}, facecolor="white")
        plt.close(fig)

    def dot(ax, x, y, color, pub=False, lo=None, hi=None, s=5, m="o"):
        if y is None:
            return
        err = None
        if lo is not None and hi is not None:
            err = np.array([[max(0.0, y - lo)], [max(0.0, hi - y)]])
        ax.errorbar(
            x,
            y,
            yerr=err,
            fmt=m,
            ms=s,
            capsize=2,
            color=color,
            mfc="white" if pub else color,
            mec=color,
            alpha=0.72 if pub else 1,
            elinewidth=1,
            mew=1.1,
            zorder=3 if pub else 4,
        )

    def legend(ax, labels, cols=3, loc="best"):
        handles = [Line2D([0], [0], color=c, marker="o", ms=4, lw=1.3, label=s) for s, c in labels]
        ax.legend(handles=handles, ncol=cols, loc=loc, fontsize=8, frameon=False)

    params = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "svg.fonttype": "path",
        "svg.hashsalt": "selectpfn",
    }
    with plt.rc_context(params):
        fig, (ax,) = title(1, "Ranking accuracy on the four simulation designs", h=5.1)
        series = ("main-0", "large", "tab_perm", "hsic", "lasso", "dart")
        matched = 0
        for j, m in enumerate(series):
            for r in marks(1, series=m):
                d = r["x"]
                x = "ABCD".index(d) + (j - 2.5) * 0.11
                y = val(16, d, m)
                dot(ax, x - 0.022, r["y"], COLORS[j], True, r["lo"], r["hi"])
                if y is not None:
                    matched += 1
                    dot(ax, x + 0.022, y, COLORS[j], False, val(16, d, m, "lo"), val(16, d, m, "hi"))
        ax.set_xticks(range(4), ["Design " + d for d in "ABCD"])
        ax.set_ylabel("Mean AUPRC")
        ax.set_ylim(-0.01, 1.04)
        ax.set_xlim(-0.48, 3.48)
        legend(ax, [(NAMES[m], c) for m, c in zip(series, COLORS)], 6, "lower center")
        save(
            fig,
            1,
            matched,
            "Bootstrap intervals over datasets. See the run table for incomplete grids and reduced models.",
        )

        fig, (ax,) = title(2, "Detection of the interaction-only variables in design C")
        labels = []
        matched = 0
        for i, m in enumerate(("main-0", "large", "ablation")):
            c = COLORS[i]
            labels.append((NAMES[m], c))
            for pub in (True, False):
                line = []
                for pt in marks(2, series=m):
                    n = int(pt["x"])
                    r = pt if pub else data.details["interaction"].get(f"{m}/{n}")
                    if r is None:
                        continue
                    y = r.get("y", r.get("estimate"))
                    if not pub:
                        matched += 1
                    line.append((n, y))
                    dot(ax, n, y, c, pub, r.get("lo"), r.get("hi"), s=6)
                if line:
                    ax.plot(*zip(*line), color=c, alpha=0.6 if pub else 1, lw=1.3, ls="--" if pub else "-")
        ax.set_xticks([100, 300, 800])
        ax.set_xlabel("Training rows")
        ax.set_ylabel("Detection probability")
        ax.set_ylim(-0.025, max(0.61, ax.get_ylim()[1]))
        legend(ax, labels, 1, "upper left")
        save(
            fig,
            2,
            matched,
            "Each dataset contributes the average of the two inclusion indicators for x₃ and x₄.",
        )

        fig, axes = title(3, "Effect of changing the interaction-only prior weight", 3, h=5.4)
        matched = 0
        ws = [0, 1, 3, 12, 30]
        ax = axes[0]
        for j, w in enumerate(ws):
            c = COLORS[j]
            pts = marks(3, "pooled", f"{w / 100:g}")
            by_t = defaultdict(list)
            for s in range(1 if w == 0 else 2):
                m = f"omega-{w:02d}-{s}"
                for r in data.get("sweep", m):
                    by_t[r["n"] * r["snr"]].append(r["hit34"])
            from .numerics import C_VAR, SIN_K2

            for pub, xy in [
                (True, [(a["x"], a["y"]) for a in pts]),
                (False, [(t * SIN_K2 / C_VAR, mean(h)) for t, h in sorted(by_t.items())]),
            ]:
                if not xy:
                    continue
                if not pub:
                    matched += 1
                ax.plot(
                    *zip(*xy),
                    ls="--" if pub else "-",
                    marker="o",
                    ms=3,
                    mfc="white" if pub else c,
                    color=c,
                    lw=1.0,
                    alpha=0.7 if pub else 1,
                )
        ax.set_xscale("log")
        ax.set_xlabel("Information index")
        ax.set_ylabel("Detection probability")
        ax.set_title("Pooled by index")
        legend(ax, [(f"{w / 100:g}", COLORS[j]) for j, w in enumerate(ws)], 1, "upper left")
        for ax, n, snr in [(axes[1], 800, 5), (axes[2], 1000, 20)]:
            for k in (0, 1):
                for pt in marks(3, f"{n}_{snr}", f"seed-{k}"):
                    w = round(pt["x"] * 100)
                    x = ws.index(w) + (-0.09 if k == 0 else 0.09)
                    dot(ax, x - 0.03, pt["y"], COLORS[k], True)
                    y = val(6, f"omega-{w:02d}-{k}", f"det_{n}")
                    if y is not None:
                        matched += 1
                    dot(ax, x + 0.03, y, COLORS[k])
            ax.set_xlabel("Prior weight")
            ax.set_title(f"n = {n:,}    SNR = {snr}")
            ax.set_xticks(range(5), [f"{w / 100:g}" for w in ws])
            legend(ax, [("Seed 0", COLORS[0]), ("Seed 1", COLORS[1])], 1, "center left")
        for ax in axes:
            ax.set_ylim(-0.04, 1.04)
        save(
            fig,
            3,
            matched,
            "The new index uses the analytic variance for independent Gaussian inputs. Right panels show individual seeds.",
        )

        fig, axes = title(4, "Reliability of the inclusion probabilities", 2)
        matched = 0
        for i, (ax, m) in enumerate(zip(axes, ("main-0", "large"))):
            ax.set_title(NAMES[m])
            ax.axhspan(-0.05, 0.05, color="#e1f3eb", zorder=0)
            ax.axhline(0, color=INK, lw=0.6)
            # Undo the small horizontal displacement used to separate v1's markers.
            shift = 0.006 if m == "main-0" else -0.006
            for r in marks(4, series=m):
                dot(ax, r["x"] + shift, r["y"], PAPER, True, r["lo"], r["hi"])
            for r in data.details["calibration"].get(m, {}).get("reliability", []):
                matched += 1
                dot(ax, r["x"], r["y"], NEW, False, r["lo"], r["hi"])
            ax.set_xlim(-0.025, 1.025)
            lim = max(0.07, *map(abs, ax.get_ylim()))
            ax.set_ylim(-lim, lim)
            ax.set_xlabel("Mean inclusion probability")
        axes[0].set_ylabel("Observed minus predicted")
        save(
            fig,
            4,
            matched,
            "The band spans ±0.05. This figure uses fixed-width bins. Tables 8 and 17 use equal-mass bins.",
        )

        fig, axes = title(5, "Knockoff+ with 20 active variables", 2)
        matched = 0
        series = ("knockoff", "lasso", "rf")
        for ax, panel in zip(axes, ("fdr", "power")):
            for i, m in enumerate(series):
                for r in marks(5, panel, m):
                    a = r["x"]
                    x = a + 0.018 * (i - 1)
                    k = panel + "_" + str(round(a * 100))
                    row = "big-exact-" + m
                    y = val(10, row, k)
                    se = val(10, row, k, "se")
                    dot(ax, x - 0.0027, r["y"], COLORS[i], True, r["lo"], r["hi"], s=6)
                    if y is not None:
                        matched += 1
                        dot(
                            ax,
                            x + 0.0027,
                            y,
                            COLORS[i],
                            False,
                            None if se is None else y - 2 * se,
                            None if se is None else y + 2 * se,
                            s=6,
                        )
            ax.set_title("False discovery rate" if panel == "fdr" else "Power")
            ax.set_xlim(0.05, 0.25)
            ax.set_xticks([0.1, 0.2])
            ax.set_xlabel("Nominal level")
            ax.set_ylim(0, max(ax.get_ylim()[1], 0.25 if panel == "fdr" else 0.85))
            if panel == "fdr":
                for a in (0.1, 0.2):
                    ax.hlines(a, a - 0.04, a + 0.04, colors=MUTED, linestyles="--", lw=1)
            legend(ax, [(NAMES[m], c) for m, c in zip(series, COLORS)], 3, "upper left")
        save(
            fig,
            5,
            matched,
            "Exact Gaussian knockoffs on designs L20 and B20. Whiskers show two standard errors for FDR.",
        )

        fig, (ax,) = title(6, "Prior mass and the exact-posterior detection threshold", h=5.2)
        r = marks(6)
        x = np.array([p["x"] for p in r])
        y = np.array([p["y"] for p in r])
        ax.plot(x, y, "o--", color=PAPER, mfc="white", label="Paper", lw=1.2)
        toy = data.details.get("toy")
        u = np.linspace(min(x), max(x), 100)
        if toy:
            ax.plot(toy["L"], toy["threshold"], "o", color=NEW, label="Independent simulation", ms=6.5)
            if toy["a"] is not None:
                ax.plot(
                    u,
                    2 * u + toy["a"] * np.sqrt(u) + toy["b"],
                    "-",
                    color=NEW,
                    lw=1.3,
                    label="New square-root fit",
                )
        ax.plot(u, 2 * u, ":", color=MUTED, lw=1.4, label="Limiting slope, 2L")
        ax.set_ylabel("50% detection threshold")
        ax.set_xlabel("Log inverse prior weight, L")
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
        ax.set_ylim(0, max(68, ax.get_ylim()[1] + 7))
        save(
            fig,
            6,
            bool(toy),
            "All 304 structures are enumerated per simulation. The fit uses only the new thresholds.",
        )
