"""Read the vector markers from v1 as a published reference, never as experimental output."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf as fitz


def color(c):
    return None if c is None else "".join("%02x" % round(255 * v) for v in c)


def center(r):
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def drawings(stem):
    doc = fitz.open("tmp/pdfs/tex/figures/fig_" + stem + ".pdf")
    lines = doc[0].get_drawings()
    grid = [x["rect"] for x in lines if color(x["color"]) == "e4e3df"]
    return lines, [r for r in grid if r.height < 1.0e-3], [r for r in grid if r.width < 1.0e-3]


def markers(lines, c):
    return [center(x["rect"]) for x in lines if color(x["fill"]) == c and len(x["items"]) == 8]


def whiskers(lines, c):
    return [
        x["rect"]
        for x in lines
        if color(x["color"]) == c and len(x["items"]) == 1 and x["rect"].width < 0.01
    ]


def ymap(h, top):
    return lambda v: top * (h[0].y0 - v) / (h[0].y0 - h[-1].y0)


def main():
    rows = []

    def record(fig, series, x, y, lo=None, hi=None, panel="main"):
        rows.append(dict(figure=fig, panel=panel, series=series, x=x, y=y, lo=lo, hi=hi))

    blue, dark, orange, green, grey = "2a78d6", "104281", "eb6834", "1baf7a", "9a9893"
    lines, h, v = drawings("auprc_by_design")
    y = ymap(h, 1.0)
    for c, m in zip(
        [blue, dark, orange, green, "eda100", "e87ba4"],
        ["main-0", "large", "tab_perm", "hsic", "lasso", "dart"],
    ):
        for d, (px, py), bar in zip("ABCD", markers(lines, c), whiskers(lines, c)):
            assert abs(px - bar.x0) < 0.01
            record(1, m, d, y(py), y(bar.y1), y(bar.y0))
    lines, h, v = drawings("design_c")
    y = ymap(h, 1.0)
    for c, m in zip([grey, blue, dark], ["ablation", "main-0", "large"]):
        band = next(z["items"] for z in lines if color(z["fill"]) == c and len(z["items"]) == 6)
        for n, (px, py) in zip([100, 300, 800], markers(lines, c)):
            edges = [y(a.y) for _, a, b in band if abs(a.x - px) < 0.02]
            record(2, m, n, y(py), min(edges), max(edges))
    lines, h, v = drawings("e8")
    y = ymap(h[:6], 1.0)
    for c, m in zip([grey, "c2dbf7", "86b6ef", blue, dark], [0, 0.01, 0.03, 0.12, 0.3]):
        for px, py in markers(lines, c)[:20]:
            t = 10 ** (2 + (px - v[0].x0) / (v[1].x0 - v[0].x0))
            record(3, m, t, y(py), panel="pooled")
    for c, label in [(blue, "800_5"), (dark, "1000_20")]:
        seen = Counter()
        for px, py in markers(lines, c):
            if px < 280:
                continue
            i = np.argmin([abs(px - a.x0) for a in v[2:]])
            record(3, f"seed-{seen[i]}", [0, 0.01, 0.03, 0.12, 0.3][i], y(py), panel=label)
            seen[i] += 1
    lines, h, v = drawings("reliability")

    def y(z):
        return (h[2].y0 - z) * 0.1 / (h[0].y0 - h[-1].y0)

    for c, m in zip([blue, dark], ["main-0", "large"]):
        for (px, py), bar in zip(markers(lines, c), whiskers(lines, c)[:10]):
            assert abs(px - bar.x0) < 0.01
            record(4, m, (px - v[0].x0) / (v[-1].x0 - v[0].x0), y(py), y(bar.y1), y(bar.y0))
    lines, h, v = drawings("knockoff")
    for c, m in zip([blue, orange, green], ["knockoff", "lasso", "rf"]):
        rectangles = [
            z["rect"] for z in lines if color(z["fill"]) == c and abs(z["rect"].y1 - h[0].y0) < 0.01
        ]
        for j, r in enumerate(rectangles):
            if j < 2:
                y = ymap(h[:7], 0.3)
                err = next(bar for bar in whiskers(lines, "0b0b0b") if abs(bar.x0 - center(r)[0]) < 0.01)
                record(5, m, [0.1, 0.2][j], y(r.y0), y(err.y1), y(err.y0), "fdr")
            else:
                record(5, m, [0.1, 0.2][j - 2], ymap(h[7:], 0.8)(r.y0), panel="power")
    lines, h, v = drawings("t50")
    y = ymap(h, 60.0)
    for px, py in markers(lines, dark)[:7]:
        record(6, "t50", 15 * (px - v[0].x0) / (v[-1].x0 - v[0].x0), y(py))
    counts = Counter(r["figure"] for r in rows)
    assert counts == {1: 24, 2: 9, 3: 118, 4: 20, 5: 12, 6: 7}, counts
    print(counts)
    with Path("reference/markers.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    L, t = np.array([(r["x"], r["y"]) for r in rows if r["figure"] == 6]).T
    X = np.column_stack([np.sqrt(L), np.ones(len(t))])
    a, b = np.linalg.lstsq(X, t - 2 * L, rcond=None)[0]

    def rmse(e):
        return float(np.mean(e**2) ** 0.5)

    heur = rmse(t - 2 * L - a * np.sqrt(L) - b)
    straight = rmse(t - np.polyval(np.polyfit(L, t, 1), L))
    ratio = t / L
    audit = dict(
        source="digitized Figure 6 points; secondary fit only",
        L=L.tolist(),
        threshold=t.tolist(),
        heuristic_rmse=heur,
        straight_rmse=straight,
        a=a,
        b=b,
        ratio=ratio.tolist(),
    )
    print(audit)
    Path("reference/figure6_refit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Figure 3 unique t:", [round(r["x"], 3) for r in rows if r["figure"] == 3 and r["series"] == 0])


if __name__ == "__main__":
    main()
