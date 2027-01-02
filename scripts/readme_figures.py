"""Redraw the six README figures from the public CSV files, without fitting any models.

From the repository root, run python scripts/readme_figures.py.
Only the six PNG files under docs/figures are written. All displayed estimates
come from the input tables at their stored precision. Counts refer to test
datasets, even where an outcome is averaged over two variables per dataset.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
PANELS = ROOT / "output" / "verification" / "panels"
RESULTS = ROOT / "output" / "compare" / "results.csv"
OMEGA = ROOT / "output" / "omega-compact" / "omega_conditions.csv"

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#232323"
GRAY = "#565656"
HAIR = "#dddddd"
SHADE = "#f6f6f6"
WIDTH, DPI = 1600, 144
NAMES = {
    "main-0": "SelectPFN",
    "lasso": "Lasso",
    "dart": "DART",
    "bart": "BART",
    "hsic": "HSIC-Lasso",
    "enet": "Elastic net",
    "scad": "SCAD",
    "mcp": "MCP",
    "dc": "DC-SIS",
    "gpard": "GP-ARD",
    "group": "Group-MCP",
    "sparse": "Sparse BNN",
    "lassonet": "LassoNet",
    "linear": "LinearPFN",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def unique(values):
    (value,) = set(values)
    return value


class Ledger:
    """Key paper and repository entries by the identifiers in results.csv."""

    def __init__(self):
        self.data = {}
        for r in read(RESULTS):
            if r["section"].startswith("Table "):
                key = (int(r["section"].split()[1]), r["row"], r["metric"], r["statistic"])
                check(key not in self.data, f"Repeated entry {key}")
                self.data[key] = r

    def get(self, table, row, metric, stat="estimate", protocol="original"):
        r = self.data[table, row, metric, stat]
        n = int(r[protocol + "_n"])
        check(n == int(r[protocol + "_expected"]), f"Unexpected test count for {row} {metric}")
        return float(r["published"]), float(r[protocol + "_value"]), n

    def three(self, table, row, metric, stat="estimate"):
        """Return the paper, Full and Reduced estimates on a comparable test grid."""
        r = self.data[table, row, metric, stat]
        n = unique(int(r[protocol + "_n"]) for protocol in ("original", "expanded"))
        expected = unique(int(r[protocol + "_expected"]) for protocol in ("original", "expanded"))
        check(
            0 < n <= expected and (n == expected or (table, metric) == (9, "bma_tab")),
            f"Check the paired grid for {row} {metric}",
        )
        return [float(r[k]) for k in ("published", "original_value", "expanded_value")], expected, n

    def intervals(self, table, row, metric):
        data = [self.three(table, row, metric, s) for s in ("estimate", "lo", "hi")]
        crs = list(zip(*(item[0] for item in data)))
        check(all(lo <= v <= hi for v, lo, hi in crs), "Invalid interval")
        return crs, unique(t[1] for t in data), unique(t[2] for t in data)


TX = (1110, 1285, 1470)


class Plot:
    """Pixel coordinates from the top left. All panels use one scale per axis."""

    def __init__(self, height, title, description, legend=True):
        self.h = height
        self.fig = Figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI, facecolor="white")
        self.canvas = FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.set_axis_off()
        self.labels = []
        self.markers = []
        self.text(40, 48, title, 36, bold=True)
        self.text(40, 99, description, 24, color=GRAY)
        if legend:
            self.key(1210, 48, ORANGE, "Paper")
            self.key(1378, 48, BLUE, "This repo")
        self.line(40, 138, 1560, 138, HAIR, 2)

    def text(self, x, y, string, size=23, *, color=INK, bold=False, align="left", bg=None):
        self.labels.append(
            self.ax.text(
                x,
                y,
                str(string),
                fontsize=size * 72 / DPI,
                family="DejaVu Sans",
                fontweight="bold" if bold else "normal",
                color=color,
                ha=align,
                va="center",
                zorder=6,
                bbox=dict(boxstyle="square,pad=0.075", fc=bg, ec="none") if bg else None,
            )
        )

    def key(self, x, y, color, label):
        self.point(x, y, color, 18)
        self.text(x + 24, y, label, 25, bold=True)

    def line(self, x0, y0, x1, y1, color=HAIR, weight=1.5, *, dashed=False, z=2):
        self.ax.plot(
            [x0, x1],
            [y0, y1],
            color=color,
            lw=weight * 72 / DPI,
            linestyle=(0, (3, 3)) if dashed else "-",
            solid_capstyle="round",
            zorder=z,
        )

    def shade(self, x, y, width, height):
        self.ax.add_patch(Rectangle((x, y), width, height, ec="none", fc=SHADE, zorder=0))

    def point(self, x, y, color, size=15, *, edge="white", z=5, open_marker=False):
        radius = size * (0.71 if color == ORANGE else 0.5) + 1
        self.markers.append((x, self.h - y, radius))
        self.ax.plot(
            x,
            y,
            marker="D" if color == ORANGE else "o",
            ms=size * 72 / DPI,
            mec=color if open_marker else edge,
            mew=1.35 if open_marker else 0.8,
            mfc="white" if open_marker else color,
            ls="none",
            zorder=z,
        )

    def series_headers(self, y):
        for k, (x, name, col) in enumerate(zip(TX, ["Paper", "Full", "Reduced"], [ORANGE, BLUE, BLUE])):
            self.point(x - 36 - 14 * (k == 2), y, col, 16, open_marker=k == 2)
            self.text(x - 16 - 14 * (k == 2), y, name, 23, bold=True)

    def interval(self, sx, y, values, k, ms=10):
        value, lo, hi = values
        col = ORANGE if k == 0 else BLUE
        self.line(sx(lo), y, sx(hi), y, col, 3, z=3)
        cap = ms / 2 + 1.5
        for edge in (lo, hi):
            self.line(sx(edge), y - cap, sx(edge), y + cap, col, 1.9, z=3)
        self.point(sx(value), y, col, ms, edge=col, open_marker=k == 2)

    def lollipop(self, x, y, length, paper, repo, bg="white", reduced=False):
        for dy, value, col in [(-18, paper, ORANGE), (18, repo, BLUE)]:
            check(0 <= value <= 1, "Rate outside [0,1]")
            end = x + value * length
            self.line(x, y + dy, end, y + dy, col, 3.0, z=3, dashed=reduced and col == BLUE)
            self.point(end, y + dy, col, 15, open_marker=reduced and col == BLUE)
            self.text(end + 18, y + dy, f"{value:.3f}", 23, bold=col == BLUE, bg=bg)

    def save(self, stem):
        """Refuse to replace an image if labels overlap or extend off the canvas."""
        self.canvas.draw()
        renderer = self.canvas.get_renderer()
        boxes = []
        for obj in self.labels:
            box = obj.get_window_extent(renderer)
            name = obj.get_text()
            check(
                box.x0 > 5 and box.y0 > 5 and box.x1 < WIDTH - 5 and box.y1 < self.h - 5,
                f"{stem}: clipped label {name}",
            )
            for other, label in boxes:
                check(not box.padded(1).overlaps(other), f"{stem}: labels {name} and {label} overlap")
            for x, y, radius in self.markers:
                check(not box.padded(radius + 3).contains(x, y), f"{stem}: marker touches {name}")
            boxes.append((box, name))
        OUT.mkdir(exist_ok=True, parents=True)
        self.canvas.print_png(OUT / (stem + ".png"), metadata={"Software": "Matplotlib"})
        print(f"{stem}: {WIDTH} x {self.h}, {len(boxes)} labels checked")
        self.fig.clear()


def prototype(ledger):
    metrics = [
        ("auprc", "Ranking", "AUPRC"),
        ("tpr", "Recall", "Share of useful variables found"),
        ("fdp", "False discoveries", "Share of selections that are wrong"),
        ("exact", "Exact recovery", "All useful variables and no others"),
    ]
    rows = [ledger.three(1, "main-0", metric) for metric, _, _ in metrics]
    n = unique(item[1] for item in rows)
    check(all(observed == n for _, _, observed in rows), "Selection counts differ")
    plot = Plot(
        660,
        "The prototype misses many useful variables",
        f"Table 1   ·   {n:,} datasets per study. I tested both models on the same simulated datasets.",
        legend=False,
    )
    plot.series_headers(186)
    for t in (0, 0.25, 0.5, 0.75, 1):
        x = 510 + 492 * t
        plot.line(x, 218, x, 573)
        plot.text(x, 609, f"{t:g}", 21, color=GRAY, align="center")
    for j, ((_, name, desc), (vals, _, _)) in enumerate(zip(metrics, rows)):
        y = 261 + 90 * j
        plot.text(43, y - 14, name, 25, bold=True)
        plot.text(43, y + 18, desc, 22, color=GRAY)
        if j:
            plot.line(40, y - 45, 1560, y - 45)
        for k, (v, col, tx) in enumerate(zip(vals, [ORANGE, BLUE, BLUE], TX)):
            yc = y + (k - 1) * 23
            x = 510 + 492 * v
            plot.line(510, yc, x, yc, col, 2.7, dashed=k == 2)
            plot.point(x, yc, col, 14, open_marker=k == 2)
            plot.text(tx, y, f"{v:.3f}", 25, bold=k == 1, align="center")
    plot.save("01-prototype")


def designs(ledger):
    methods = ["main-0", "lasso", "dart", "hsic"]
    values = {(letter, m): ledger.get(16, letter, m) for letter in "ABCD" for m in methods}
    n = unique(v[2] for v in values.values())
    gaps = {k: r - p for k, (p, r, _) in values.items()}
    check(
        min(gaps["D", m] for m in methods) > max(abs(gaps[d, m]) for d in "ABC" for m in methods),
        "Revisit the design comparison",
    )
    plot = Plot(
        710,
        "On D, all four methods score higher here",
        f"Table 16   ·   Mean AUPRC on {n:,} datasets per design. The two studies are closer on A–C.",
    )
    for j, d in enumerate("ABCD"):
        left = 242 + 333 * j
        if d == "D":
            plot.shade(left - 25, 153, 334, 529)
        plot.text(left + 134, 191, f"Design {d}", 27, bold=True, align="center")
        for t in (0, 0.5, 1):
            plot.line(left + 210 * t, 228, left + 210 * t, 628)
            plot.text(left + 210 * t, 660, f"{t:g}", 21, color=GRAY, align="center")
        for i, m in enumerate(methods):
            y = 273 + i * 104
            if j == 0:
                plot.text(40, y, NAMES[m], 25, bold=i == 0)
            plot.lollipop(left, y, 210, *values[d, m][:2], bg=SHADE if d == "D" else "white")
    for i in range(3):
        plot.line(40, 325 + i * 104, 1560, 325 + i * 104)
    plot.save("03-designs")


def advantages(ledger):
    rows = defaultdict(list)
    for record in read(PANELS / "standard_pairs.csv"):
        method = record["reference"]
        table = int(record["table"])
        stats, expected, n = ledger.intervals(table, "main-0-vs-" + method, "delta")
        check(n == expected == int(record["cases"]), "Mismatched paired test counts")
        full = [float(record[k]) for k in ("estimate", "lo", "hi")]
        check(all(isclose(x, y, abs_tol=1e-12) for x, y in zip(stats[1], full)), "Mismatched intervals")
        check(all(-0.08 < lo <= v <= hi < 0.52 for v, lo, hi in stats), "Recheck interval range")
        rows[table].append((NAMES[method], stats, n))
    check({t: len(v) for t, v in rows.items()} == {15: 12, 20: 3}, "Paired comparison panel changed")
    check(all(lo > 0 for _, stats, _ in rows[15] for _, lo, _ in stats), "Recheck main comparisons")
    check([m for m, stats, _ in rows[20] if stats[2][2] < 0] == ["LinearPFN"], "Recheck LinearPFN")
    plot = Plot(
        1230,
        "The prototype leads on the main test but trails LinearPFN at 20 predictors",
        "Mean paired AUPRC difference, SelectPFN minus baseline. Positive values favor SelectPFN. Whiskers show 95% intervals.",
        legend=False,
    )

    def sx(d):
        return 365 + 1230 * d

    for t in range(-1, 6):
        x = sx(t / 10)
        plot.line(x, 211, x, 889, GRAY if not t else HAIR, 2 if not t else 1.5)
        plot.line(x, 974, x, 1147, GRAY if not t else HAIR, 2 if not t else 1.5)
        plot.text(x, 1188, f"{t / 10:.1f}", 22, color=GRAY, align="center")
    for table, y0 in ((15, 181), (20, 940)):
        n = unique(item[2] for item in rows[table])
        desc = "Main grid" if table == 15 else "20 predictors"
        plot.shade(40, y0 - 26, 1520, 52)
        plot.text(56, y0, f"Table {table}   ·   {desc}   ·   {n:,} pairs per baseline", 24, bold=True)
        plot.series_headers(y0)
        for i, (name, stats, _) in enumerate(sorted(rows[table], key=lambda item: item[1][0][0])):
            y = y0 + 60 + 56 * i
            plot.text(50, y, name, 22, bold=name == "LinearPFN")
            if i:
                plot.line(40, y - 28, 1560, y - 28, "#ededed", 1, z=1)
            for k, vals in enumerate(stats):
                plot.interval(sx, y + (k - 1) * 15, vals, k, 7.3)
                plot.text(TX[k], y, f"{vals[0]:+.3f}".replace("-", "−"), 23, align="center", bold=k == 1)
    plot.save("02-advantages")


def interactions(ledger):
    # The 1% evaluation arrived after results.csv was frozen. This public
    # diagnostic stores the same test counts and rates for all four runs.
    data = read(ROOT / "analysis" / "gaps" / "interactions.csv")
    controls = read(OMEGA)
    models = ("omega-00-0", "omega-01-0", "omega-30-0", "main-0")
    count = unique(int(r["cases"]) for r in data if int(r["n"]))
    plot = Plot(
        738,
        "Higher interaction weights help less here",
        f"Table 6   ·   Detection of x₃ and x₄, counted separately. Seed 0, {count} datasets per setting.",
        legend=False,
    )
    plot.series_headers(48)
    plot.text(43, 190, "Training", 25, bold=True)
    for i, model in enumerate(models):
        if model == "main-0":
            plot.shade(40, 543, 1520, 105)
            plot.text(53, 599, "Full", 26, bold=True)
        else:
            y = 282 + i * 104
            plot.text(53, y - 15, f"ω = {int(model.split('-')[1]) / 100:.3f}", 24, bold=True)
            plot.text(53, y + 17, "Reduced", 21, color=GRAY)
        if i < 2:
            plot.line(40, 334 + i * 104, 1560, 334 + i * 104)
    for j, (n, snr) in enumerate(((800, 5), (1000, 20))):
        x = 286 + 644 * j
        plot.text(x, 190, f"{n:,} rows   ·   Signal-to-noise ratio {snr}", 25, bold=True)
        for t in (0, 0.25, 0.5, 0.75, 1):
            plot.line(x + t * 507, 228, x + t * 507, 642)
            plot.text(x + t * 507, 686, f"{t:g}", 21, align="center", color=GRAY)
        rates = []
        for i, model in enumerate(models):
            (r,) = [r for r in data if r["model"] == model and int(r["n"]) == n and int(r["snr"]) == snr]
            ref = ledger.data[6, model, f"det_{n}", "estimate"]
            p = float(ref["published"])
            repo = float(r["rate"])
            check(
                int(r["targets"]) == 2 * count and isclose(repo, int(r["detected"]) / (2 * count)),
                "Unmatched interaction decisions",
            )
            check(int(r["step"]) == (80000 if i == 3 else 40000), "Check interaction schedules")
            if model != "omega-01-0":
                _, value, cases = ledger.get(
                    6, model, f"det_{n}", protocol="original" if i == 3 else "compact_omega"
                )
                check(cases == count and isclose(value, repo), "Check the frozen comparison")
            if i in (0, 2):
                (checkrow,) = [
                    q for q in controls if q["model"] == model and int(q["n"]) == n and int(q["snr"]) == snr
                ]
                check(isclose(float(checkrow["detection"]), repo), "Endpoint mismatch")
            plot.lollipop(
                x,
                599 if i == 3 else 282 + i * 104,
                507,
                p,
                repo,
                bg=SHADE if i == 3 else "white",
                reduced=i < 3,
            )
            rates.append((p, repo))
        check(0 < rates[2][1] - rates[0][1] < rates[2][0] - rates[0][0], "Check weight comparison")
    plot.save("04-interactions")


def prediction(ledger):
    sim, real = (ledger.intervals(t, "main-0", m) for t, m in [(9, "bma_tab"), (13, "tab_ratio")])
    tab = read(PANELS / "table9_estimates.csv")
    for k, step in enumerate((80000, 4000), 1):
        (audit,) = [
            r
            for r in tab
            if r["model"] == "main-0" and int(r["step"]) == step and int(r["cases"]) == sim[2]
        ]
        check(
            all(
                isclose(v, float(audit[field]), abs_tol=1e-10)
                for v, field in zip(sim[0][k], ("bma_tab", "lo", "hi"))
            ),
            "Simulation ratio mismatch",
        )
    check(
        sim[0][0][2] < 1 and sim[0][1][2] < 1 and sim[0][2][1] > 1 and all(r[1] > 1 for r in real[0]),
        "Check the RMSE interpretation",
    )
    plot = Plot(
        720,
        "My Full model has lower error only in simulation",
        "SelectPFN’s RMSE divided by TabPFN’s. Whiskers show 95% confidence intervals.",
        legend=False,
    )

    def sx(v):
        return 320 + (v - 0.9) * 1200

    plot.text(320, 184, "Lower error for SelectPFN", 22, bold=True)
    plot.text(1040, 184, "Lower error for TabPFN", 22, bold=True, align="right")
    plot.text(1214, 184, "Ratio", 22, bold=True, align="right")
    plot.text(1536, 184, "95% interval", 22, bold=True, align="right")
    for t in range(9, 16):
        x = sx(t / 10)
        plot.line(x, 277, x, 411, GRAY if t == 10 else HAIR, 2 if t == 10 else 1.5)
        plot.line(x, 515, x, 649, GRAY if t == 10 else HAIR, 2 if t == 10 else 1.5)
        plot.text(x, 683, f"{t / 10:.1f}", 22, color=GRAY, align="center")
    for j, (series, expected, n) in enumerate((sim, real)):
        y = 236 + 238 * j
        plot.shade(40, y - 24, 1520, 48)
        counts = [f"{expected:,}", f"{n:,} of {expected:,}" if n < expected else f"{n:,}"]
        caption = (
            "Table 9   ·   Simulated responses" if j == 0 else "Table 13   ·   Observed OpenML responses"
        )
        unit = "datasets" if j == 0 else "splits"
        plot.text(55, y, caption, 24, bold=True)
        plot.text(1536, y, f"Paper {counts[0]}   ·   This repo {counts[1]} {unit}", 22, align="right")
        for k, (label, vals) in enumerate(zip(("Paper", "Full", "Reduced"), series)):
            yc = y + 61 + 47 * k
            v, lo, hi = vals
            check(0.9 < lo <= v <= hi < 1.5, "RMSE interval exceeds range")
            plot.point(66, yc, ORANGE if k == 0 else BLUE, 17, open_marker=k == 2)
            plot.text(93, yc, label, 24, bold=k == 1)
            plot.interval(sx, yc, vals, k, 15)
            plot.text(1214, yc, f"{v:.3f}", 24, align="right", bold=True)
            plot.text(1536, yc, f"[{lo:.3f}, {hi:.3f}]", 23, align="right", color=GRAY)
    plot.save("05-prediction")


def generator(ledger):
    weights = [
        r
        for r in read(PANELS / "design_D_by_weight.csv")
        if int(r["step"]) == 80000 and r["study"] == "main"
    ]
    n = unique(int(w["cases"]) for w in weights)
    (primary,) = [float(r["auprc"]) for r in weights if int(r["seed"]) == 0]
    other = sorted(float(r["auprc"]) for r in weights if int(r["seed"]) != 0)
    paper, _, paper_n = ledger.get(16, "D", "main-0")
    (summary,) = [
        r
        for r in read(PANELS / "design_D_sensitivity.csv")
        if int(r["step"]) == 80000 and r["study"] == "main"
    ]
    above = sum(v > primary for v in other)
    check(
        len(other) == int(summary["alternatives"]) == 64
        and isclose(mean(other), float(summary["mean"]))
        and above == int(summary["higher"])
        and isclose(primary, float(summary["original"]))
        and n == int(summary["cases"]),
        "Generator sensitivity inputs disagree",
    )
    plot = Plot(
        575,
        f"Only {above} of {len(other)} other draws yield a higher AUPRC on D",
        f"I kept SelectPFN, inputs and standardized noise fixed across {n:,} cases. Each grey dot is a new response network.",
        legend=False,
    )
    plot.key(60, 191, ORANGE, f"Paper   {paper:.3f}")
    plot.text(60, 235, f"Table 16   ·   {paper_n:,} cases", 22, color=GRAY)
    plot.key(565, 191, GRAY, f"Other draws   {mean(other):.3f}")
    plot.text(565, 235, f"Mean over {len(other)} networks", 22, color=GRAY)
    plot.key(1130, 191, BLUE, f"This repo   {primary:.3f}")
    plot.text(1130, 235, f"Original draw   ·   {n:,} cases", 22, color=GRAY)

    def sx(v):
        check(0.5 < v < 0.85, "Revisit the distribution range")
        return 90 + (v - 0.50) / 0.35 * 1420

    base = 432
    for tick in range(50, 86, 5):
        x = 90 + (tick - 50) / 35 * 1420
        plot.line(x, 285, x, base, HAIR, 1.5)
        plot.text(x, 470, f"{tick / 100:.2f}", 22, color=GRAY, align="center")
    plot.line(90, base, 1510, base, GRAY, 1.7)
    for v, col in [(primary, BLUE), (paper, ORANGE), (mean(other), GRAY)]:
        plot.line(sx(v), 276, sx(v), base, col, 3, dashed=col == GRAY)
        plot.point(sx(v), 276, col, 16)
    # The abscissa is exact. Stack only dots that would overlap.
    right_edges = []
    for val in other:
        x = sx(val)
        layer = next((k for k, end in enumerate(right_edges) if end < x), len(right_edges))
        if layer == len(right_edges):
            right_edges.append(0)
        right_edges[layer] = x + 19
        y = base - 17 - layer * 21
        check(y > 295, "Dot stacks no longer fit")
        plot.point(x, y, GRAY, 18)
    plot.text(800, 534, "Mean AUPRC on design D", 24, align="center", bold=True)
    plot.save("06-generator")


def main():
    ledger = Ledger()
    for draw in (prototype, advantages, designs, interactions, prediction, generator):
        draw(ledger)


if __name__ == "__main__":
    main()
