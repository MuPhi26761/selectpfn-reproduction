"""Audit the same public synthetic batches on two hosts, without evaluating a model.

The producer runs once in the unpacked benchmark directory. Its NPZ contains only
deterministic simulated draws, no checkpoints or runtime/account identifiers.
The comparison requires a matching digest for each *entire* batch on both hosts
before interpreting any component. Indices in the JSON are one-based.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy

COMPONENTS = ("features", "responses", "labels", "forced_mask", "sample_flag", "uniform_1", "uniform_2")


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def expect(value, wanted):
    if value != wanted:
        raise ValueError(f"Unexpected value {value!r}, expected {wanted!r}")


def as_parts(batch):
    _, x, y, labels, _, samplers, _ = batch
    return dict(zip(COMPONENTS, (x, y, labels, *samplers), strict=True))


def batch_digest(i, n, fields):
    b, total, p = fields["features"].shape
    digest = hashlib.sha256(json.dumps([i, (total, n, p, b)]).encode())
    for key in COMPONENTS:
        digest.update(np.ascontiguousarray(fields[key]).tobytes())
    return digest.hexdigest()


def inputs(bench, cfg):
    for i in (*bench.PHASE2, *bench.PHASE3, *bench.STRESS):
        batch = bench.prepare(i, cfg, bench.train.task_batch(i, cfg))
        fields = as_parts(batch)
        expect(batch_digest(i, batch[4], fields), batch[-1])
        yield i + 1, batch[4], fields, batch[-1]


def versions():
    return dict(numpy=np.__version__, scipy=scipy.__version__)


def emit(root, record, digest, dest):
    """Run on the original host using only the already verified benchmark source."""
    expect(sha(record), digest)
    ref = json.loads(record.read_text())
    for script, key in (("a100_benchmark.py", "source_sha256"), ("selectpfn/train.py", "train_sha256")):
        expect(sha(root / script), ref[key])
    if dest.exists():
        raise FileExistsError(dest)
    sys.path.insert(0, str(root.resolve()))
    import a100_benchmark as bench

    expect(ref["config"], bench.train.config("main-0"))
    draws = {"versions": np.array(json.dumps(versions()))}
    seen = set()
    for step, _, parts, observed in inputs(bench, ref["config"]):
        expect(observed, ref["input_hashes"][str(step)])
        seen.add(str(step))
        for name, data in parts.items():
            draws[f"{step}_{name}"] = data
    expect(seen, set(ref["input_hashes"]))
    partial = dest.with_suffix(".partial")
    with partial.open("xb") as sink:
        np.savez_compressed(sink, **draws)
    os.replace(partial, dest)
    print(len(seen), "verified batches", dest.name, dest.stat().st_size, sha(dest), flush=True)


def measure(a, b):
    expect(b.shape, a.shape)
    expect(b.dtype, a.dtype)
    if not np.isfinite(b).all() or not np.isfinite(a).all():
        raise ValueError("Non-finite draw")
    exact = (a.view(np.uint32) == b.view(np.uint32)) if a.dtype == np.float32 else (a == b)
    different = ~exact
    diff = b[different].astype(np.float64) - a[different].astype(np.float64)
    delta = np.abs(diff)
    return dict(
        size=a.size,
        bits_differ=int(different.sum()),
        values_differ=int(np.count_nonzero(diff)),
        tasks_affected=int(different.reshape(len(a), -1).any(1).sum()),
        max_abs=float(delta.max(initial=0)),
        sum_squares=float(diff @ diff),
        above_1e_6=int((delta > 1e-6).sum()),
        above_1e_4=int((delta > 1e-4).sum()),
    )


def combine(rows):
    out = {}
    for key in COMPONENTS:
        measures = [r["parts"][key] for r in rows]
        sums = {k: sum(m[k] for m in measures) for k in measures[0] if k != "max_abs"}
        sums["rms"] = float(np.sqrt(sums.pop("sum_squares") / sums["size"]))
        sums["max_abs"] = max(m["max_abs"] for m in measures)
        out[key] = sums
    return out


def compare(archive, digest, measurements, report, local):
    from scripts import a100_benchmark as bench

    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Require the printed SHA-256")
    expect(sha(archive), digest)
    audit = json.loads(report.read_text())
    expect(sha(measurements), audit["benchmark_sha256"])
    remote = json.loads(measurements.read_text())
    source = json.loads(local.read_text())
    cfg = bench.train.config("main-0")
    expect(cfg, remote["config"])
    expect(set(remote["input_hashes"]), set(source["inputs"]))
    keys = {"versions"} | {f"{s}_{k}" for s in source["inputs"] for k in COMPONENTS}
    with zipfile.ZipFile(archive) as z:
        expect(len(z.infolist()), len(keys))
        expect(set(z.namelist()), {k + ".npy" for k in keys})
        if sum(f.file_size for f in z.infolist()) > 70_000_000:
            raise ValueError("Larger than the fixed panel")
    rows = []
    with np.load(archive, allow_pickle=False) as data:
        host = json.loads(str(data["versions"].item()))
        expect(set(host), set(versions()))
        for step, n, a, original in inputs(bench, cfg):
            b = {k: data[f"{step}_{k}"] for k in COMPONENTS}
            expect(original, source["inputs"][str(step)]["sha256"])
            expect(n, source["inputs"][str(step)]["context"])
            other = batch_digest(step - 1, n, b)
            expect(other, remote["input_hashes"][str(step)])
            parts = {k: measure(a[k], b[k]) for k in COMPONENTS}
            identical = all(not v["bits_differ"] for v in parts.values())
            expect(identical, original == other)
            rows.append(dict(step=step, identical=identical, tasks=len(a["features"]), parts=parts))
    expect(len(rows), audit["paired_input_hashes"])
    exact = sum(r["identical"] for r in rows)
    expect(exact, audit["local_byte_matches"])
    return dict(
        benchmark_sha256=sha(measurements),
        inputs_sha256=digest,
        local_versions=versions(),
        remote_versions=host,
        batches=len(rows),
        identical=exact,
        tasks=sum(r["tasks"] for r in rows),
        summary=combine(rows),
        batches_detail=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("emit", "compare"))
    p.add_argument("archive", type=Path)
    p.add_argument("sha256", help="Paired benchmark SHA for emit, downloaded NPZ SHA for compare")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--audit", type=Path, default=Path("output/verification/a100/audit.json"))
    p.add_argument("--local", type=Path, default=Path("output/verification/a100-local-inputs.json"))
    p.add_argument("--out", type=Path, default=Path("output/verification/a100/input-parity.json"))
    a = p.parse_args()
    if a.action == "emit":
        emit(a.root, a.record, a.sha256, a.archive)
        return
    result = compare(a.archive, a.sha256, a.record, a.audit, a.local)
    raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.out.exists() and a.out.read_text() != raw:
        raise FileExistsError(a.out)
    a.out.write_text(raw)
    print(result["identical"], "/", result["batches"], "identical batches")
    for key, row in result["summary"].items():
        print(key, row["values_differ"], "/", row["size"], row["max_abs"], row["tasks_affected"])


if __name__ == "__main__":
    main()
