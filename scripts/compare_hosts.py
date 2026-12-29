"""Compare repeat fits and assemble a single, pre-specified source per method and study.

Disjoint or partially completed fits from different platforms are never spliced.
An optional snapshot only includes baseline and exact controls. With equal
coverage the original local fit wins. All hashes and counts are reported even
if the candidate differs or is incomplete. Selection never uses performance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

METRICS = (
    "selected",
    "indices",
    "nulls",
    "null_share",
    "rmse",
    "ratio_noise",
    "auprc",
    "auroc",
    "tpr",
    "fdp",
    "fnr",
    "fpr",
    "exact",
    "fdr_10",
    "power_10",
    "fdr_20",
    "power_20",
    "w",
    "pip",
    "log_pred",
    "log_evidence",
)
IDENTITY = (
    "design",
    "snr",
    "n",
    "p",
    "rho",
    "rep",
    "source",
    "data_seed",
    "columns",
    "method_seed",
    "active",
    "type",
    "group",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def controllable(study, method):
    from selectpfn.bench import STUDIES
    from selectpfn.numerics import NUMERIC_N

    if study == "knockoff":
        return method in ("lasso", "rf")
    if study == "numerics":
        return method in NUMERIC_N
    return method in STUDIES.get(study, "").split()


def inventory(base):
    files = defaultdict(list)
    for f in sorted(base.glob("*/*.jsonl")):
        group = (f.parent.name, f.name.split(".")[0])
        if controllable(*group):
            files[group].append(f)
    return dict(files)


def records(paths):
    rows = {}
    settings = None
    checks = []
    for f in paths:
        meta = f.with_suffix(".meta.json")
        opts = json.loads(meta.read_text()) if meta.is_file() else {}
        if settings is not None and settings != opts:
            raise ValueError(f"Different method settings across {paths}")
        settings = opts
        h = hashlib.sha256()
        size = 0
        with f.open("rb") as file:
            for i, line in enumerate(file, 1):
                if not line.endswith(b"\n"):
                    break
                r = json.loads(line)
                k = r["key"]
                if k in rows:
                    raise ValueError(f"Duplicate key {k} in {f}:{i}")
                if r.get("method", f.name.split(".")[0]) != f.name.split(".")[0]:
                    raise ValueError(f"Method mismatch at {f}:{i}")
                rows[k] = r
                size += len(line)
                h.update(line)
        checks.append((f, size, h.hexdigest()))
        if meta.is_file():
            checks.append((meta, meta.stat().st_size, digest(meta)))
    return rows, settings, checks


def copy_prefix(checks, directory):
    for path, size, sha in checks:
        dest = directory / path.parent.name / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest(dest) != sha:
                raise FileExistsError(f"Different file at {dest}. Use a fresh snapshot.")
            continue
        with path.open("rb") as f:
            data = f.read(size)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Modified source {path}")
        with dest.open("xb") as out:
            out.write(data)


def same_identity(a, b):
    # The earliest local records did not yet store all deterministic seeds.
    available = set(a) & set(b)
    return all(a[k] == b[k] for k in IDENTITY if k in available)


def compare(study, method, left, right, source):
    common = sorted(set(left) & set(right))
    train = test = other = missing = 0
    fields = defaultdict(list)
    disagreements = []
    for key in common:
        a, b = left[key], right[key]
        fail = []
        if not same_identity(a, b):
            other += 1
            fail.append("design_or_seed")
        for field in ("fingerprint", "test_fingerprint"):
            if field not in a or field not in b:
                if field == "fingerprint" and study != "numerics":
                    missing += 1
                    fail.append("missing_train_hash")
                continue
            if a[field] != b[field]:
                if field == "fingerprint":
                    train += 1
                else:
                    test += 1
                fail.append(field)
        if fail:
            disagreements.append(
                dict(
                    study=study,
                    method=method,
                    case=key,
                    issue="|".join(fail),
                    local=a.get("fingerprint"),
                    colab=b.get("fingerprint"),
                    test_local=a.get("test_fingerprint"),
                    test_colab=b.get("test_fingerprint"),
                )
            )
            continue
        for metric in METRICS:
            if metric not in a or metric not in b:
                continue
            x, y = a[metric], b[metric]
            if metric == "indices":
                d = float(set(x) != set(y))
                fields[metric].append((d, d, d))
            elif isinstance(x, list):
                errors = [abs(v - u) for u, v in zip(x, y, strict=True)]
                if errors:
                    fields[metric].append(
                        (
                            math.fsum(y) / len(y) - math.fsum(x) / len(x),
                            math.fsum(errors) / len(errors),
                            max(errors),
                        )
                    )
            else:
                fields[metric].append((y - x, abs(y - x), abs(y - x)))
    info = dict(
        study=study,
        method=method,
        local=len(left),
        colab=len(right),
        overlap=len(common),
        seed_or_design_mismatch=other,
        train_mismatch=train,
        test_mismatch=test,
        missing_train_hash=missing,
        comparable=len(common) - len(disagreements),
        chosen=source,
    )
    stats = []
    for metric, vals in sorted(fields.items()):
        n = len(vals)
        x, y, z = zip(*vals)
        stats.append(
            dict(
                study=study,
                method=method,
                metric=metric,
                comparable=n,
                mean_colab_minus_local=math.fsum(x) / n,
                mean_absolute_difference=math.fsum(y) / n,
                largest_absolute_difference=max(z),
                identical=sum(v == 0 for v in z),
                within_1e_10=sum(v <= 1e-10 for v in z),
            )
        )
    return info, stats, disagreements


def write_csv(dest, items, header=None):
    if not items and not header:
        return
    with dest.open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=header or list(items[0]))
        out.writeheader()
        out.writerows(items)


def audit_excluded(items):
    """Explain excluded inputs without reintroducing them into host agreement statistics."""
    from selectpfn.comparability import equivalent, evidence_list

    fields = {
        "fingerprint": ("local", "colab", False),
        "test_fingerprint": ("test_local", "test_colab", True),
    }
    proofs = {}
    unknown = []
    for row in items:
        for issue in row["issue"].split("|"):
            if issue not in fields:
                unknown.append(row)
                break
            left, right, test = fields[issue]
            if not equivalent(row["case"], row[left], row[right], proofs, test=test):
                unknown.append(row)
                break
    return dict(
        excluded=len(items),
        explained=len(items) - len(unknown),
        distinct=evidence_list(proofs),
        unresolved=unknown,
    )


def host_report(
    local, colab, out, snapshot=None, verify_rounding=False, prediction_extension=None, shap_extension=None
):
    left, right = inventory(local), inventory(colab)
    if not right:
        raise ValueError("No compatible control records discovered in the Colab directory")
    if snapshot and (
        snapshot.resolve() in (local.resolve(), colab.resolve())
        or (snapshot.is_dir() and any(snapshot.iterdir()))
    ):
        raise ValueError("Create a fresh snapshot outside the raw experiment directories")
    out.mkdir(exist_ok=True, parents=True)
    if prediction_extension is not None:
        from scripts.tab_prediction import CONTROL, STUDY, primary_control

        if snapshot is None:
            raise ValueError("A prediction extension needs a fresh snapshot")
        dest = snapshot.parent / (snapshot.name + "-prediction-source")
        repeats = primary_control(local, prediction_extension, dest)
        if repeats:
            left[STUDY, CONTROL] = [dest / STUDY / (CONTROL + ".jsonl")]
            print("Verified local prediction repeats", repeats)
    if shap_extension is not None:
        from scripts import shap_panel

        if snapshot is None:
            raise ValueError("A SHAP extension needs a fresh snapshot")
        dest = snapshot.parent / (snapshot.name + "-shap-source")
        repeats = shap_panel.primary_control(local, shap_extension, dest)
        if repeats:
            left[shap_panel.STUDY, shap_panel.METHOD] = [dest / shap_panel.RELATIVE]
            print("Verified local SHAP repeats", repeats)
    tables, metrics, issues, files = [], [], [], []
    for study, method in sorted(left.keys() | right.keys()):
        key = (study, method)
        a, amd, checks = records(left.get(key, ()))
        b, bmd, cchecks = records(right.get(key, ()))
        if a and b and amd != bmd:
            raise ValueError(f"Method options differ for {study}/{method}: {amd} vs {bmd}")
        source = "local" if len(a) >= len(b) and a else "colab"
        group, stats, exceptions = compare(study, method, a, b, source)
        if b:
            print(
                study,
                method,
                len(a),
                len(b),
                "overlap",
                group["overlap"],
                "comparable",
                group["comparable"],
                "chosen",
                source,
            )
        tables.append(group)
        metrics.extend(stats)
        issues.extend(exceptions)
        for label, check in zip(("local", "colab"), (checks, cchecks)):
            for f, size, sha in check:
                files.append(
                    dict(
                        study=study,
                        method=method,
                        source=label,
                        included=label == source,
                        path=str(f),
                        bytes=size,
                        sha256=sha,
                    )
                )
        if snapshot:
            copy_prefix(checks if source == "local" else cchecks, snapshot)
    write_csv(out / "coverage.csv", tables)
    write_csv(
        out / "differences.csv",
        metrics,
        list(
            dict.fromkeys(
                [
                    "study",
                    "method",
                    "metric",
                    "comparable",
                    "mean_colab_minus_local",
                    "mean_absolute_difference",
                    "largest_absolute_difference",
                    "identical",
                    "within_1e_10",
                ]
            )
        ),
    )
    write_csv(out / "inputs.csv", files)
    write_csv(
        out / "mismatches.csv",
        issues,
        ["study", "method", "case", "issue", "local", "colab", "test_local", "test_colab"],
    )
    if verify_rounding:
        excluded = audit_excluded(issues)
        (out / "excluded_inputs.json").write_text(json.dumps(excluded, indent=2) + "\n")
        if excluded["unresolved"]:
            print("Unresolved excluded inputs", len(excluded["unresolved"]))
    if snapshot:
        if any(t["seed_or_design_mismatch"] or t["missing_train_hash"] for t in tables):
            raise ValueError("Unresolved dataset differences. Snapshot cannot be used.")
        from scripts.check_runs import audit

        report = audit(snapshot, verify_rounding=verify_rounding)
        (out / "snapshot_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return tables, metrics, issues


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("colab", type=Path)
    p.add_argument("--local", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("output/verification/hosts"))
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--verify-rounding", action="store_true")
    p.add_argument("--prediction-extension", type=Path, help="Local 8-estimator TabPFN prediction study")
    p.add_argument("--shap-extension", type=Path, help="Local 8-estimator TabPFN SHAP study")
    a = p.parse_args()
    host_report(
        a.local, a.colab, a.out, a.snapshot, a.verify_rounding, a.prediction_extension, a.shap_extension
    )
