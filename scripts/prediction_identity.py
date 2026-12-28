"""Regenerate the two synthetic splits behind Table 9 without refitting any model.

Read the frozen experiment records only. The predictions are checked against
their own selection runs, and the TabPFN comparison is limited to shared cases.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from scripts.package import checksum
from scripts.tab_prediction import CONTROL, CONTROL_HEADER, REPEATS, STUDY, keys
from selectpfn.data import DEFAULT_TEST, dataset, grid, seed

OUT = Path("output")
PROOF = OUT / "verification"


def check_case(case, d, selection, prediction, reference=None):
    """Compare fingerprints of regenerated arrays and the identity of the selected variables."""
    x, y = selection, prediction
    train, test = d.fingerprint(), d.test_fingerprint()
    if len(d.test) != DEFAULT_TEST or y["active"] != d.active.tolist():
        raise ValueError(f"Different active variables or test size at {case.key}")
    if any(
        x[k] != y[k]
        for k in (
            "key",
            "fingerprint",
            "method",
            "model",
            "step",
            "q",
            "indices",
            "active",
            "auprc",
            "auroc",
            "exact",
        )
    ):
        raise ValueError(f"Different selection pass at {case.key}")
    q = np.asarray(y["q"])
    if (
        q.shape != (case.p,)
        or not np.all((0 <= q) & (q <= 1))
        or np.flatnonzero(q > 0.5).tolist() != y["indices"]
    ):
        raise ValueError(f"Different selection rule at {case.key}")
    if (
        y["draws"] != 64
        or y["rmse"] != y["bma_rmse"]
        or not math.isclose(y["oracle_rmse"], y["oracle_noise"] * d.sigma, rel_tol=1e-12)
    ):
        raise ValueError(f"Unexpected prediction or noise scale at {case.key}")
    if reference is not None and (
        (reference["method"], reference["backend"], reference["precision"], reference["ensemble"])
        != (CONTROL, "mlx", "fp32", 8)
        or reference["method_seed"] != str(seed(case.key, CONTROL) % (2**31 - 1))
    ):
        raise ValueError(f"Different TabPFN method at {case.key}")
    for r in (y, reference):
        if r is None:
            continue
        if (
            any(r.get(k) != v for k, v in case.metadata().items())
            or (r["fingerprint"], r["test_fingerprint"]) != (train, test)
            or any(not 0 < r[k] < math.inf for k in ("rmse", "oracle_rmse", "ratio_noise"))
            or not math.isclose(r["ratio_noise"] * d.sigma, r["rmse"], rel_tol=1e-12)
        ):
            raise ValueError(f"Different training or test data at {case.key}")
    return f"{case.key} {train} {test}\n".encode()


def read(z, folder, study, name):
    stem = f"{folder}/{study}/{name}"
    meta = json.loads(z.read(stem + ".meta.json"))
    if (meta["study"], meta["method"]) != (study, name):
        raise ValueError("Invalid metadata for " + stem)
    with z.open(stem + ".jsonl") as stream:
        rows = {}
        for line in stream:
            record = json.loads(line)
            key = record["key"]
            if key in rows or not line.endswith(b"\n"):
                raise ValueError("Duplicate or incomplete row in " + stem)
            rows[key] = record
    return meta, rows


def verify(z, spec, name, full):
    root, control = spec["root"], spec["controls_root"]
    if f"{root}/{STUDY}/{name}.jsonl" not in z.namelist():
        return None
    h, rows = read(z, root, STUDY, name)
    if len(rows) < 7200:
        return None
    meta, training = read(z, root, "main", name)
    tab, base = read(z, control, STUDY, CONTROL)
    members = ("method", "step", "device", "sha256", "precision", "config", "full_schedule")
    target = {"main-0": 80000, "large": 120000} if full else {"main-0": 4000, "large": 6000}
    if (
        any(h[k] != meta[k] for k in members)
        or h["full_schedule"] is not full
        or h["step"] != h["config"]["steps"]
        or h["draws"] != 64
        or not h["packed"]
        or h["step"] != target[name]
    ):
        raise ValueError("Inconsistent trained model")
    if tab != CONTROL_HEADER or not any(
        len(base) == 144 * n and set(base) == set(keys(n)) for n in REPEATS
    ):
        raise ValueError("Reference must contain complete registered repeats")
    if set(rows) != set(keys(50)) or set(rows) != set(training):
        raise ValueError("Incomplete simulation grid")
    digest = hashlib.sha256()
    pips = 0
    seen = set()
    for case in grid(STUDY, 50):
        x, y = training[case.key], rows[case.key]
        if (y["method"], y["model"], y["step"]) != (name, h["sha256"][:16], h["step"]):
            raise ValueError("Different SelectPFN weights")
        digest.update(check_case(case, dataset(case), x, y, base.get(case.key)))
        seen.add((y["fingerprint"], y["test_fingerprint"]))
        pips += len(y["q"])
    if len(seen) != len(rows):
        raise ValueError("Repeated data under different simulation keys")
    return dict(
        model=name,
        step=h["step"],
        weights=h["sha256"],
        full_training=full,
        cases=len(rows),
        test_rows=len(rows) * DEFAULT_TEST,
        selection_probabilities=pips,
        paired_cases=len(base),
        data_fingerprints_sha256=digest.hexdigest(),
    )


def audit(archive, manifest):
    if checksum(archive) != manifest["archive_sha256"]:
        raise ValueError("Record archive digest mismatch")
    checks = []
    with zipfile.ZipFile(archive) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("Duplicate records in archive")
        for spec in (manifest, *manifest["secondary"]):
            if spec["report"] not in ("output/report", "output/extended") or not spec["controls_root"]:
                continue
            for name in ("main-0", "large"):
                result = verify(z, spec, name, spec["report"] == "output/report")
                if result:
                    checks.append(result)
    if len({r["data_fingerprints_sha256"] for r in checks}) > 1:
        raise ValueError("Different regenerated datasets between models")
    return dict(archive_sha256=manifest["archive_sha256"], models=checks)


if __name__ == "__main__":
    proof = audit(OUT / "SelectPFN-records.zip", json.loads((PROOF / "record_manifest.json").read_bytes()))
    print(proof)
    (PROOF / "prediction_identity.json").write_text(json.dumps(proof, indent=2) + "\n")
