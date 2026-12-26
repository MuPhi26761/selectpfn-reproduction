"""Freeze a balanced, score-blind panel for the reduced-cost reproduction.

Run with --controls pointing to a verified compare_hosts snapshot. The result
is suitable as one root for selectpfn.report and the independent replay.
Training history, original identifiers and available evaluation metadata are
retained. No result from another training budget may fill a missing case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from scripts.budget_plan import keys, schedule
from scripts.check_runs import audit, panel_keys
from selectpfn.bench import STUDIES
from selectpfn.budget import PANELS, PLAN, control_panel
from selectpfn.evaluate import state_hash
from selectpfn.plan import profile_options
from selectpfn.prior import batch_spec
from selectpfn.train import config, init_net
from selectpfn.transfer import validate

SHARED_NUMERICS = ("toy", "moments", "audit", "openml")


def shared_numerics(source, dest=None):
    """The four non-neural checks have no training schedule or panel reduction."""
    summary = {}
    for name in SHARED_NUMERICS:
        src = source / "numerics" / f"{name}.jsonl"
        if not src.is_file():
            continue
        keys = panel_keys("numerics", name)
        with src.open("rb") as rows:
            for raw in rows:
                key = json.loads(raw)["key"]
                if key not in keys or not raw.endswith(b"\n"):
                    raise ValueError(f"Invalid key or incomplete line in {src}")
                del keys[key]
        if keys:
            if dest is not None:
                continue
            raise ValueError(f"Shared grid must be complete at {src}")
        from selectpfn.numerics import NUMERIC_N

        summary[name] = dict(records=NUMERIC_N[name], sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        if dest is not None:
            output = dest / "numerics"
            output.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, output / src.name)
    return summary


def specifications(panel):
    """The two high-cost TabPFN importance analyses get one split per setting."""
    for item in schedule("budget"):
        yield "model", item, item["study"], panel
    for study, methods in {**STUDIES, "knockoff": "rf lasso", "numerics": "gp dart gpard meta"}.items():
        for method in methods.split():
            task, use = control_panel(study, method, panel)
            yield "control", dict(study=study, method=method), task, use


@lru_cache(maxsize=64)
def identifiers(task, panel, method=None):
    if panel == "paper" and method in ("tab_perm", "tab_shap"):
        from selectpfn.data import grid

        return tuple(c.key for c in grid(task, 10 if method == "tab_perm" else 20))
    return tuple(keys(task, panel))


def eligible(task, panel, method):
    return identifiers(task, panel, method if method in ("tab_perm", "tab_shap") else None)


def digest(labels):
    return hashlib.sha256(("".join(k + "\n" for k in labels)).encode()).hexdigest()


@lru_cache(maxsize=32)
def counts(name, step):
    cfg = config(name, **profile_options("budget", name))
    tasks = cells = 0
    multiplier = 2 if cfg["prior"]["kind"] == "knockoff" else 1
    for k in range(step):
        n, _, p, number = batch_spec(k, cfg)
        tasks += number
        cells += number * n * p * multiplier
    return tasks, cells


def validate_model(job, meta, sha=None):
    name = job["model"]
    target = config(name, **profile_options("budget", name))
    wanted = dict(
        method=job["method"],
        study=job["study"],
        step=job["step"],
        config=target,
        full_schedule=False,
        draws=job["draws"] or None,
    )
    if any(meta.get(k) != v for k, v in wanted.items()) or meta.get("full_schedule") is not False:
        raise ValueError(f"Inconsistent budget configuration at {name}/{job['study']}")
    if sha is not None and sha != meta["sha256"]:
        raise ValueError(f"Weight identity mismatch at {name}/{job['study']}")
    if tuple(meta[k] for k in ("tasks", "cells")) != counts(name, job["step"]):
        raise ValueError(f"Unexpected training simulation stream for {name}")
    return meta["sha256"]


def weights(checkpoints, job):
    name, step = job["model"], job["step"]
    path = checkpoints / name / f"model-{step}.pt"
    state = validate(path.read_bytes(), "budget", name, training=False)
    if state["step"] != step or (state["tasks"], state["cells"]) != counts(name, step):
        raise ValueError(f"Unexpected checkpoint counters at {path}")
    net = init_net(state["config"])
    net.load_state_dict(state["model"], strict=True)
    return state_hash(net)


def selected(source, study, method, desired, strict=False):
    """Contract shards into canonical grid order, only stopping at a truncated trailing row."""
    chosen, first = {}, None
    folder = source / study
    want = set(desired)
    for f in sorted(folder.glob(method + "*.jsonl")):
        if f.name.split(".")[0] != method:
            continue
        cfg = f.with_suffix(".meta.json")
        spec = json.loads(cfg.read_text()) if cfg.is_file() else {}
        if study != "numerics" and (spec.get("study"), spec.get("method")) != (study, method):
            raise ValueError(f"Invalid source header at {f}")
        if first is None:
            first = spec
        if first != spec:
            raise ValueError(f"Shards differ in method metadata at {f}")
        with f.open("rb") as rows:
            for line in rows:
                if not line.endswith(b"\n"):
                    if strict:
                        raise ValueError(f"Incomplete record in frozen file {f}")
                    break
                row = json.loads(line)
                key = row["key"]
                if key not in want:
                    if strict:
                        raise ValueError(f"Unexpected key at {f} for {key}")
                    continue
                if key in chosen:
                    raise ValueError(f"Duplicate key at {f} for {key}")
                if method.startswith("tab_") and row.get("ensemble") != spec["ensemble"]:
                    raise ValueError(f"Ensemble differs at {key}")
                chosen[key] = line
    return first, {k: chosen[k] for k in desired if k in chosen}


def put(dest, study, method, meta, records):
    if not records:
        return
    path = dest / study / f"{method}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.writelines(records.values())
    if meta:
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def verified_response_rerun(spec, records, replay, desired):
    """Use one complete replay when its only changes are timing and recorded test hashes."""
    other, rows = selected(replay, "response", "tab_all", desired)
    if not rows or len(rows) != len(desired):
        return records, 0
    if other != spec or rows.keys() != records.keys():
        raise ValueError("Different response replay specification or panel")
    for key, raw in rows.items():
        source, new = json.loads(records[key]), json.loads(raw)
        old_test, new_test = source.pop("test_fingerprint", None), new.pop("test_fingerprint", None)
        if not new_test or (old_test and old_test != new_test):
            raise ValueError(f"Different or missing response test split at {key}")
        for record in source, new:
            record.pop("seconds", None)
        if source != new:
            raise ValueError(f"Different response replay at {key}")
    return rows, len(rows)


def freeze(models, controls, dest, panel="balanced", tab=None, checkpoints=None, response_replay=None):
    """Select by key and predeclared method. Never select a source using its scores."""
    if dest.exists():
        raise FileExistsError("Use a new frozen directory")
    if not controls.is_dir():
        raise FileNotFoundError(controls)
    root = checkpoints or models.parent / "checkpoints"
    signatures, replayed = {}, 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        frozen = Path(tmp) / "cases"
        for role, job, task, use in specifications(panel):
            method, study = job["method"], job["study"]
            source = models if role == "model" else controls
            if tab and method in ("tab_perm", "tab_shap") and (tab / study / f"{method}.jsonl").exists():
                source = tab
            desired = eligible(task, use, method)
            spec, records = selected(source, study, method, desired)
            if response_replay and (study, method) == ("response", "tab_all"):
                records, replayed = verified_response_rerun(spec, records, response_replay, desired)
            if records and role == "model":
                identifier = (job["model"], job["step"])
                if identifier not in signatures:
                    signatures[identifier] = weights(root, job)
                validate_model(job, spec, signatures[identifier])
            put(frozen, study, method, spec, records)
        shared = shared_numerics(controls, frozen)
        if not frozen.exists():
            raise ValueError("No observations")
        result = audit(frozen, verify_rounding=True)
        result["panel"] = panel
        result["shared_numerics"] = shared
        result["tab_response_replays"] = replayed
        result["weight_digests"] = {f"{k[0]}/{k[1]}": v for k, v in signatures.items()}
        frozen.rename(dest)
    return result


def inventory(frozen, panel="balanced"):
    """Check frozen keys and configurations without reloading any checkpoint."""
    seen, rows, identities = set(), [], {}
    for role, job, task, use in specifications(panel):
        method, study = job["method"], job["study"]
        desired = eligible(task, use, method)
        spec, records = selected(frozen, study, method, desired, strict=True)
        if records:
            seen.add((study, method))
        spec = spec or {}
        if role == "model" and records:
            identifier = (job["model"], job["step"])
            sha = identities.setdefault(identifier, spec["sha256"])
            validate_model(job, spec, sha)
        rows.append(
            dict(
                role=role,
                study=study,
                method=method,
                schedule=job.get("model", ""),
                update=job.get("step", ""),
                panel=use,
                settings=PLAN[task][0],
                target=len(desired),
                observed=len(records),
                complete=len(records) == len(desired),
                paper=len(eligible(task, "paper", method)),
                draws=spec.get("draws") or "",
                ensemble=spec.get("ensemble", ""),
                inference=spec.get("device", ""),
                precision=spec.get("precision", ""),
                train_devices=" ".join(dict.fromkeys(z["device"] for z in spec.get("history", []))),
                train_precision=" ".join(dict.fromkeys(z["precision"] for z in spec.get("history", []))),
                expected_sha256=digest(desired),
                observed_sha256=digest(records),
                weights=spec.get("sha256", ""),
            )
        )
    actual = {(f.parent.name, f.stem) for f in frozen.glob("*/*.jsonl")}
    seen.update(
        ("numerics", name) for name in SHARED_NUMERICS if (frozen / "numerics" / f"{name}.jsonl").is_file()
    )
    if actual != seen:
        raise ValueError(f"Unrecognized files in {frozen} {actual ^ seen}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/budget/results"))
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--tab", type=Path, default=Path("runs/budget/tab-controls"))
    parser.add_argument("--response-replay", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--panel", choices=PANELS, default="balanced")
    parser.add_argument("--audit", type=Path, required=True)
    a = parser.parse_args()
    result = freeze(a.models, a.controls, a.dest, a.panel, a.tab, response_replay=a.response_replay)
    summary = inventory(a.dest, a.panel)
    a.audit.parent.mkdir(parents=True, exist_ok=True)
    a.audit.write_text(json.dumps(result, indent=2) + "\n")
    for role in ("model", "control"):
        jobs = [r for r in summary if r["role"] == role]
        print(
            role,
            sum(r["observed"] for r in jobs),
            "of",
            sum(r["target"] for r in jobs),
            "records,",
            sum(r["complete"] for r in jobs),
            "of",
            len(jobs),
            "complete jobs",
        )
