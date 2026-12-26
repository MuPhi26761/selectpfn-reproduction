"""Verify a notebook export, including checkpoint tensors and a CPU vs CUDA check."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records(data):
    return [json.loads(row) for row in data.splitlines() if row.strip()]


def check_data(z, prefix, local):
    stats = {}
    files = sorted(n for n in z.namelist() if n.startswith(prefix + "results/") and n.endswith(".jsonl"))
    metadata = None
    deltas = {}
    for fname in files:
        rows = records(z.read(fname))
        path = fname.removeprefix(prefix)
        stats[path] = len(rows)
        if len({r["key"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicated record in {path}")
        meta = json.loads(z.read(fname[:-6] + ".meta.json"))
        if "sha256" in meta:
            if metadata and metadata["sha256"] != meta["sha256"]:
                raise ValueError("Mixed model parameters in the check profile")
            if meta["full_schedule"] or meta["step"] != 12:
                raise ValueError("Mismatched check profile")
            metadata = meta
        if not local:
            continue
        base = {r["key"]: r for r in records((local / path).read_bytes())}
        if set(base) != {r["key"] for r in rows}:
            raise ValueError(f"CPU cases differ in {path}")
        for r in rows:
            ref = base[r["key"]]
            for k in ("data_seed", "fingerprint", "test_fingerprint", "active", "columns"):
                if r.get(k) != ref.get(k):
                    raise ValueError(f"Different {k} in {path} {r['key']}")
            for k in ("q", "auprc", "auroc", "selected", "tpr", "fdp", "ratio_noise", "rmse", "bma_rmse"):
                if k not in r:
                    continue
                delta = (
                    max(abs(x - y) for x, y in zip(r[k], ref[k], strict=True))
                    if isinstance(r[k], list)
                    else abs(r[k] - ref[k])
                )
                key = f"{r['method']}/{k}"
                deltas[key] = max(deltas.get(key, 0), delta)
    if sum(stats.values()) != 9 or not metadata:
        raise ValueError("The pipeline check should yield exactly nine cases.")
    report = json.loads(z.read(prefix + "report/summary.json"))
    entries = len(list(csv.DictReader(io.StringIO(z.read(prefix + "report/comparison.csv").decode()))))
    charts = [n for n in z.namelist() if n.startswith(prefix + "report/figures/") and n.endswith(".svg")]
    if entries != 1465 or report["statuses"].get("match", 0) or len(charts) != 6:
        raise ValueError("Check run leaked into comparisons or report is incomplete")
    return dict(
        records=stats,
        evaluation=metadata,
        target_fields=entries,
        charts=len(charts),
        paired_with_cpu=bool(local),
        max_absolute_cpu_differences=deltas,
    )


def verify_log(rows, cfg):
    if not rows or rows[-1]["step"] > cfg["steps"]:
        raise ValueError("Invalid training endpoint")
    prev = dict(step=0, tasks=0, cells=0, seconds=-1)
    for row in rows:
        for k in ("step", "tasks", "cells", "seconds"):
            if not row[k] > prev[k]:
                raise ValueError(f"Invalid order for {k} at {row['step']}")
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError("Nonfinite training log")
        prev = row


def verify_shapes(log, cfg):
    from selectpfn.prior import batch_spec
    from selectpfn.train import schedule

    tasks = cells = start = 0
    for row in log:
        for i in range(start, row["step"]):
            total, _, features, bs = batch_spec(i, cfg)
            tasks += bs
            cells += bs * total * features * (2 if cfg["name"] == "knockoff" else 1)
        if (
            row["tasks"] != tasks
            or cells != row["cells"]
            or not math.isclose(schedule(cfg, row["step"] - 1), row["lr"], rel_tol=1e-12)
        ):
            raise ValueError(f"Cannot reconstruct log counters at step {row['step']}")
        start = row["step"]


def verify(path, profile, name, local=None, work=None):
    if path.stat().st_size > 4 * 1024**3:
        raise ValueError("Unexpected export size")
    with path.open("rb") as fp:
        archive_sha = hashlib.file_digest(fp, "sha256").hexdigest()
    prefix = f"{profile}/"
    run = f"{prefix}checkpoints/{name}/"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Repeated filenames")
        for item in z.infolist():
            loc = PurePosixPath(item.filename)
            if (
                loc.is_absolute()
                or len(loc.parts) < 3
                or (loc.parts[0] != profile and loc.parts[:2] != ("cloud-controls", "results"))
                or loc.parts[1] not in ("checkpoints", "results", "report")
                or ".." in loc.parts
                or "\\" in item.filename
                or str(loc) != item.filename
                or item.file_size > 1024**3
                or (item.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Unexpected export member {item.filename}")
        if sum(x.file_size for x in z.infolist()) > 10 * 1024**3 or z.testzip():
            raise ValueError("Oversized or damaged archive")
        cfg = json.loads(z.read(run + "config.json"))
        log = records(z.read(run + "training.jsonl"))
        verify_log(log, cfg)
        out = dict(
            profile=profile,
            name=name,
            archive_sha256=archive_sha,
            files=len(names),
            config=cfg,
            last=log[-1],
            log_records=len(log),
        )
        if profile == "check":
            out.update(check_data(z, prefix, local))
            if local:
                base = records((local / "checkpoints" / name / "training.jsonl").read_bytes())
                for a, b in zip(base, log, strict=True):
                    for key in ("step", "tasks", "cells", "lr"):
                        if a[key] != b[key]:
                            raise ValueError(f"Different CPU and CUDA training schedule at {key}")
                out["max_absolute_cpu_differences"].update(
                    {
                        k: max(abs(a[k] - b[k]) for a, b in zip(base, log, strict=True))
                        for k in ("selection_bce", "prediction_nll")
                    }
                )
        else:
            from selectpfn.transfer import validate

            verify_shapes(log, cfg)
            state = validate(z.read(run + "latest.pt"), profile, name)
            if cfg != state["config"] or any(state[k] != log[-1][k] for k in ("step", "cells", "tasks")):
                raise ValueError("Config or counters disagree with checkpoint")
            out.update(
                history=state["history"],
                parameters=sum(p.numel() for k, p in state["model"].items() if not k.startswith("bars.")),
                checkpoint_sha256=sha(z.read(run + "latest.pt")),
                schedule_verified=True,
            )
        if work:
            folder = work / profile / "checkpoints" / name
            data = {}
            for n in names:
                if n.startswith(run) and re.fullmatch(
                    r"(?:latest\.pt|model-\d+\.pt|training\.jsonl|config\.json)", n[len(run) :]
                ):
                    data[n[len(run) :]] = z.read(n)
            if folder.exists():
                if any(
                    not (folder / k).is_file() or (folder / k).read_bytes() != v for k, v in data.items()
                ):
                    raise FileExistsError(f"Training states differ in {folder}")
            else:
                folder.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                    staged = Path(tmp) / "stage"
                    staged.mkdir()
                    for k, v in data.items():
                        (staged / k).write_bytes(v)
                    os.replace(staged, folder)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--profile", default="check", choices=["check", "paper", "compact", "short"])
    p.add_argument("--run", default="main-0")
    p.add_argument("--local", type=Path, help="Local output directory for the CPU check")
    p.add_argument("--work", type=Path, help="New folder to restore the validated training state")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = verify(args.archive, args.profile, args.run, args.local, args.work)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
