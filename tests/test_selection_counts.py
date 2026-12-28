import csv
import json

import pytest

from scripts.budget_panel import eligible, put
from scripts.knockoff_audit import MODEL_COUNTS, model_counts
from selectpfn.data import SIZES


def test_counts_use_both_constructions_of_the_same_cases(tmp_path):
    root = tmp_path / "study"
    ids = eligible("knockoff", "balanced", "knockoff")
    assert len(ids) == 960
    header = dict(study="knockoff", method="knockoff", sha256="a" * 64, step=3000)
    data = {}
    for key in ids:
        prefix, kind = key.rsplit("/", 1)
        design = key.split("/")[1]
        size = SIZES[design]
        columns = int(key.split("/")[3])
        x = dict(
            method="knockoff",
            key=key,
            type=kind,
            step=3000,
            model="a" * 16,
            fingerprint=prefix,
            data_seed=prefix,
            group="big" if size == 20 else "small",
            design=design,
            active=list(range(size)),
            p=columns,
            w=[0.0] * columns,
            fdr_10=0,
            fdr_20=0,
            power_10=0,
            power_20=0,
        )
        data[key] = (json.dumps(x) + "\n").encode()
    put(root, "knockoff", "knockoff", header, data)
    assert model_counts(root, tmp_path, "balanced")
    with (tmp_path / MODEL_COUNTS).open() as f:
        counts = list(csv.DictReader(f))
    assert len(counts) == 8 and all(x["nonempty"] == "0" for x in counts)
    x["fingerprint"] = "other"
    data[key] = (json.dumps(x) + "\n").encode()
    put(tmp_path / "bad", "knockoff", "knockoff", header, data)
    with pytest.raises(ValueError, match="same underlying data"):
        model_counts(tmp_path / "bad", tmp_path, "balanced")
