"""Recalculate published summaries using only the public reference material.

This script does not read or write experiment outputs. Do not mix these dependent
cross-checks into the independent comparison ledger.
"""

import csv
import itertools
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
import pymupdf as fitz
from scipy.optimize import brentq

root = Path("reference")


def csv_rows(file):
    with (root / file).open(newline="") as fp:
        return list(csv.DictReader(fp))


def save_csv(file, rows):
    with (root / file).open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def recover_reliability(total):
    """Infer the horizontal displacement and recover integer trial counts.
    Check both the reported spread and observed fraction on each bin.
    """
    pdf = Path("tmp/pdfs/tex/figures/fig_reliability.pdf")
    with fitz.open(pdf) as doc:
        s = doc[0].read_contents().decode("latin-1")
    # Use the double-precision translations in the graphics stream. The graphics
    # library's rounded bounding boxes introduce error in the largest bins.
    left, bottom, width, height = map(
        float, re.search(r"q ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n", s).groups()
    )
    scale = height / 0.12
    bars = np.array(re.findall(r"([\d.]+) ([\d.]+) m\n\1 ([\d.]+) l\n\nS", s), float)
    allrows = []
    stats = {}
    for j, name in enumerate(("main-0", "large")):
        z = np.array(re.findall(r"1 0 0 1 ([-\d.]+) ([-\d.]+) cm /M" + str(j) + " Do", s), float)
        x, y = np.cumsum(z[:10], 0).T
        printed = (x - left) / width
        gap = (y - bottom - height / 2) / scale
        idx = np.argmin(abs(x[:, None] - bars[:, 0]), 1)
        assert np.max(abs(x - bars[idx, 0])) < 1e-5
        lo = (bars[idx, 1] - bottom - height / 2) / scale
        hi = (bars[idx, 2] - bottom - height / 2) / scale
        err = 0.5 * (hi - lo)
        assert np.max(abs((lo + hi) / 2 - gap)) < 1e-8

        def infer(shift):
            p = printed + gap + shift
            return p * (1 - p) * (1.96 / err) ** 2

        offset = brentq(lambda z: infer(z).sum() - total, -0.02, 0.02)
        shift = round(offset, 3)
        p = printed + gap + shift
        n = np.rint(infer(shift)).astype(int)
        # Largest bin absorbs the sub-pixel rounding uncertainty of the whiskers.
        n[0] = total - int(n[1:].sum())
        k = np.rint(n * p).astype(int)
        freq = k / n
        mean = freq - gap
        half = 1.96 * np.sqrt(freq * (1 - freq) / n)
        assert max(abs(p - freq)) < 3.0e-8 and max(abs(half - err)) < 2.0e-8
        for b in range(10):
            allrows.append(
                dict(
                    model=name,
                    bin=b,
                    display_x=printed[b],
                    offset=shift,
                    mean_pip=mean[b],
                    observed=freq[b],
                    gap=gap[b],
                    n=n[b],
                    active=k[b],
                    low=lo[b],
                    high=hi[b],
                )
            )
        stats[name] = dict(
            unrounded_correction=offset,
            shift=shift,
            total=int(n.sum()),
            active=int(k.sum()),
            max_gap=float(max(abs(gap))),
            equal_width_ece=float(np.average(abs(gap), weights=n)),
            max_frequency_residual=float(max(abs(p - freq))),
            max_error_bar_residual=float(max(abs(half - err))),
        )
    assert stats["main-0"]["active"] == stats["large"]["active"]
    save_csv("figure4_recovery.csv", allrows)
    return stats


def main():
    targets = {
        (int(r["table"]), r["row"], r["metric"], r["statistic"]): r["published"]
        for r in csv_rows("targets.csv")
    }
    markers = csv_rows("markers.csv")

    def points(no, panel="main"):
        return [r for r in markers if int(r["figure"]) == no and r["panel"] == panel]

    checks = []

    def compare(key, source, value, tolerance=1.0e-6):
        label = targets[key]
        target = float(label)
        unit = float(Decimal(1).scaleb(Decimal(label).as_tuple().exponent))
        # Values exactly half a printed unit away depend on unreported rounding.
        delta = abs(float(value) - target)
        result = (
            "consistent"
            if delta < unit * 0.5 - tolerance
            else "boundary"
            if delta <= unit * 0.5 + tolerance
            else "different"
        )
        checks.append(
            dict(
                table=key[0],
                row=key[1],
                metric=key[2],
                statistic=key[3],
                source=source,
                derived=float(value),
                printed=label,
                check=result,
            )
        )

    def v(t, m, k, s="estimate"):
        return float(targets[t, m, k, s])

    audit = {"scope": "Secondary checks only. All inputs are published in v1."}
    means = defaultdict(list)
    for r in points(1):
        m = r["series"]
        for col, stat in [("y", "estimate"), ("lo", "lo"), ("hi", "hi")]:
            compare((16, r["x"], m, stat), "Figure 1", r[col])
        means[m].append(float(r["y"]))
    for m, z in means.items():
        compare((1, m, "auprc", "estimate"), "Figure 1 mean", np.mean(z))
    for key in targets:
        t, name, field, stat = key
        if t == 2:
            assert targets[key] == targets[15, name, field, stat]
        if t == 4:
            assert targets[key] == targets[18, name, field, stat]
    audit["duplicate_cells"] = {
        "table_2_in_15": sum(k[0] == 2 for k in targets),
        "table_4_in_18": sum(k[0] == 4 for k in targets),
    }
    # Recover exact counts for design C. There are 540 datasets at each n.
    det = []
    for r in points(2):
        hit = round(float(r["y"]) * 1080)
        assert abs(float(r["y"]) - hit / 1080) < 1.0e-6
        m = r["series"]
        det.append(dict(model=m, n=int(r["x"]), variables_detected=hit, total=1080, rate=hit / 1080))
        if r["x"] == "800" and m != "large":
            compare((5, m, "hit34", "estimate"), "Figure 2", hit / 1080)
    save_csv("figure2_counts.csv", det)
    counts = Counter(
        a * b for a, b in itertools.product((100, 200, 300, 500, 800, 1000), (1, 2, 5, 10, 20))
    )
    rec = []
    ratios = []
    for w in ("0", "0.01", "0.03", "0.12", "0.3"):
        seen = [r for r in points(3, "pooled") if r["series"] == w]
        assert len(seen) == len(counts)
        for z, r in zip(sorted(counts), seen):
            trials = counts[z] * 200 * (1 if w == "0" else 2)
            number = round(float(r["y"]) * trials)
            assert abs(float(r["y"]) - number / trials) < 1.0e-6
            ratios.append(float(r["x"]) / z)
            rec.append(
                dict(
                    weight=w,
                    n_times_snr=z,
                    index=float(r["x"]),
                    detected=number,
                    trials=trials,
                    rate=number / trials,
                )
            )
    audit["figure_3"] = dict(scale=float(np.median(ratios)), max_spread=float(np.ptp(ratios)))
    save_csv("figure3_counts.csv", rec)
    for panel in ("800_5", "1000_20"):
        for r in points(3, panel):
            n = int(panel.split("_")[0])
            m = f"omega-{round(float(r['x']) * 100):02d}-{r['series'][-1]}"
            compare(
                (6, m, "det_" + str(n), "estimate"), "Figure 3 seed panel", round(200 * float(r["y"])) / 200
            )
    strata = defaultdict(int)
    for (t, name, field, stat), s in targets.items():
        if t == 17 and field == "pairs":
            strata[name.split("=")[0].rstrip(">")] += int(s)
    assert len(set(strata.values())) == 1
    audit["strata_totals"] = dict(strata)
    audit["figure_4"] = recover_reliability(next(iter(strata.values())))
    for panel in ("fdr", "power"):
        for r in points(5, panel):
            key = (10, "big-exact-" + r["series"], panel + "_" + str(round(100 * float(r["x"]))))
            compare((*key, "estimate"), "Figure 5", r["y"])
            if panel == "fdr":
                compare((*key, "se"), "Figure 5 error bar", (float(r["hi"]) - float(r["lo"])) / 4)
    audit["figure_6"] = json.loads((root / "figure6_refit.json").read_text())
    for k in ("auprc", "exact", "C", "ece", "exact_C800"):
        x = [v(11, "main-" + str(i), k) for i in range(3)]
        compare((11, "mean", k, "estimate"), "Table 11 rounded seeds", np.mean(x))
        compare((11, "mean", k, "sd"), "Table 11 rounded seeds", np.std(x, ddof=1))
    audit["comparisons"] = dict(Counter(c["check"] for c in checks))
    save_csv("secondary_checks.csv", checks)
    (root / "secondary.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print("Checks", audit["comparisons"])
    print("Discrepancies", *[r for r in checks if r["check"] == "different"][:8])
    print(audit["figure_4"])


if __name__ == "__main__":
    main()
