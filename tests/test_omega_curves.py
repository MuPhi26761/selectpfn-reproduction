import csv
from collections import Counter
from itertools import product

import numpy as np
import pytest

from scripts import omega_curves as curves
from scripts.bilan import figure3_guide
from scripts.release_status import filehash
from selectpfn.report import write_csv


def fits(names):
    scores, meta = {}, {}
    for name in names:
        offset = 0.5 if name.endswith("-0") else 1.0
        scores[name] = {"hit34": np.full(3000, offset)}
        meta[name] = dict(
            model=name, steps=40000, seed=int(name[-1]), omega=int(name[6:8]) / 100, cases=3000
        )
    return scores, meta


def test_a_positive_weight_with_one_seed_keeps_a_partial_curve(tmp_path):
    names = ["omega-00-0", "omega-30-0"]
    scores, meta = fits(names)
    rows = curves.pooled(scores, meta)
    assert len(rows) == 40
    for point in rows:
        assert point["detection"] == 0.5
        assert point["slots"] == point["cases_per_seed"] * 2
        if point["weight"] == 0.3:
            assert point["paper_slots"] == 2 * point["slots"]
            assert point["same_count"] is None and point["difference"] is None
        else:
            assert point["difference"] == 0.5 - point["inferred_paper_rate"]
    root = tmp_path / "omega-compact"
    root.mkdir()
    write_csv(root / curves.FILE, rows)
    write_csv(root / "omega_diagnostic.csv", list(meta.values()))
    spec = dict(
        secondary=[
            dict(report="output/omega-compact", report_sha256={f.name: filehash(f) for f in root.iterdir()})
        ]
    )
    guide = "\n".join(figure3_guide(tmp_path, spec))
    assert "3 000 / 6 000" in guide and "5 415 / 12 000 | En attente" in guide
    assert "40 000" in guide
    with (root / curves.FILE).open(newline="") as src:
        grid = list(csv.DictReader(src))
    grid[-1]["same_count"] = "True"
    with pytest.raises(ValueError, match="Inconsistent Figure 3 rate"):
        curves.summaries(grid, names, 40000)
    with pytest.raises(ValueError, match="Inconsistent Figure 3 models"):
        curves.summaries(grid[:-1], names, 40000)


def test_pooled_decisions_preserve_both_variables_and_all_cells():
    multiplicity = Counter(n * s for n, s in product((100, 200, 300, 500, 800, 1000), (1, 2, 5, 10, 20)))
    scores, meta = fits(curves.NAMES)
    rows = curves.pooled(scores, meta)
    assert len(rows) == 100 and len({r["n_times_snr"] for r in rows}) == 20
    assert sum(r["slots"] for r in rows) == 9 * 3000 * 2
    for item in rows:
        assert item["slots"] == item["paper_slots"]
        assert item["same_seed_count"] and item["difference"] is not None
        assert item["cases_per_seed"] == 100 * multiplicity[item["n_times_snr"]]
        assert item["detection"] == (0.75 if item["weight"] else 0.5)
    scores["omega-00-0"]["hit34"][0] = 0.6
    with pytest.raises(ValueError, match="number of selected"):
        curves.pooled(scores, meta)
    scores["omega-00-0"]["hit34"][0] = 1
    meta["omega-00-0"]["steps"] = 2000
    with pytest.raises(ValueError, match="one training schedule"):
        curves.pooled(scores, meta)
