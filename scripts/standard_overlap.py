"""Count distinct input and test cases across the nine final evaluation series.

Read either the exported results folder or the portable record archive without
extracting it. Compare fingerprints, selection probabilities and predictions
on shared cases. Calibration has its own sequential IDs and no input digests.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

EXPECTED = {
    "main": 7200,
    "low": 2400,
    "support": 9720,
    "sweep": 3000,
    "calibration": 10000,
    "known": 1400,
    "response": 350,
    "prediction": 7200,
    "support_predict": 9720,
}
PREDICT = {"response", "prediction", "support_predict"}


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).digest()


def summarize(series, expected=EXPECTED):
    inputs, fingerprints, predictions, held_out = {}, {}, {}, {}
    seen, counts = {}, []
    model = None
    for study, size in expected.items():
        header, records = series(study)
        if model is None:
            model = header["sha256"]
        if (
            header["sha256"] != model
            or not re.fullmatch("[0-9a-f]{64}", model)
            or header["step"] != 80000
            or header["full_schedule"] is not True
            or header["method"] != "main-0"
            or header["study"] != study
        ):
            raise ValueError(f"Different model or evaluation header in {study}")
        old_inputs, old_predictions = len(inputs), len(predictions)
        keys = seen[study] = set()
        for r in records:
            k = r["key"]
            if not k or k in keys or (r["method"], r["step"], r["model"]) != ("main-0", 80000, model[:16]):
                raise ValueError(f"Duplicate key or inconsistent model in {study}")
            keys.add(k)
            if len(r["q"]) != r.get("columns", r["p"]) or not all(0 <= x <= 1 for x in r["q"]):
                raise ValueError(f"Inconsistent probabilities in {study}")
            if study == "calibration":
                continue
            fp = r["fingerprint"]
            decision = digest([fp, r["q"], r["indices"], r.get("active"), r["selected"]])
            if not fp or fingerprints.setdefault(fp, k) != k or inputs.setdefault(k, decision) != decision:
                raise ValueError(f"Inconsistent selection or input identity for {k}")
            if study in PREDICT:
                errors = [r[field] for field in ("rmse", "bma_rmse", "mpm_rmse", "crps")]
                if study != "response":
                    errors.append(r["oracle_rmse"])
                if (
                    not r["test_fingerprint"]
                    or r["draws"] != 64
                    or not all(math.isfinite(x) for x in errors)
                ):
                    raise ValueError(f"Invalid prediction in {study}")
                prediction = digest([r["test_fingerprint"], errors])
                if held_out.setdefault(r["test_fingerprint"], k) != k:
                    raise ValueError(f"Different keys share a held-out fingerprint for {k}")
                if predictions.setdefault(k, prediction) != prediction:
                    raise ValueError(f"Held-out rows or errors differ for {k}")
        if len(keys) != size:
            raise ValueError(f"Incomplete series {study}")
        calibration = size if study == "calibration" else 0
        if calibration and keys != {str(i) for i in range(size)}:
            raise ValueError("Calibration IDs are not consecutive")
        additional = len(inputs) - old_inputs
        tests = len(predictions) - old_predictions
        counts.append(
            dict(
                study=study,
                evaluations=size,
                new_inputs=additional,
                repeated_inputs=size - additional - calibration,
                calibration_ids=calibration,
                new_tests=tests,
                repeated_tests=size - tests if study in PREDICT else 0,
                model_sha256=model,
            )
        )
    for source, target in (("main", "prediction"), ("support", "support_predict")):
        if target in seen and seen[source] != seen[target]:
            raise ValueError(f"Different input grids for {source} and {target}")
    return counts


def read_series(folder):
    def series(study):
        root = folder / study
        header = json.loads((root / "main-0.meta.json").read_bytes())

        def records():
            with (root / "main-0.jsonl").open("rb") as f:
                for line in f:
                    yield json.loads(line)

        return header, records()

    return summarize(series)


def audit(source):
    if source.is_dir():
        return read_series(source)
    with zipfile.ZipFile(source) as z:
        anchors = [
            name
            for name in z.namelist()
            if re.fullmatch(
                r"runs/colab/studies-paper-[a-f0-9]{12}/paper/results/main/main-0\.meta\.json", name
            )
        ]
        if len(anchors) != 1 or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Expected one verified standard export")
        return read_series(zipfile.Path(z, anchors[0].removesuffix("main/main-0.meta.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=Path("output/SelectPFN-records.zip"))
    p.add_argument("--out", type=Path, default=Path("output/verification/standard_overlap.csv"))
    args = p.parse_args()
    counts = audit(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=counts[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(counts)
    print({k: sum(row[k] for row in counts) for k in list(counts[0])[1:-1]})


if __name__ == "__main__":
    main()
