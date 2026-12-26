"""Verify a trusted multi-model snapshot before making it available for reuse."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from scripts.check_colab import verify_log, verify_shapes
from scripts.check_runs import audit, require
from selectpfn.evaluate import state_hash
from selectpfn.plan import PROFILES, profile_options
from selectpfn.train import REGISTRY, config, init_net, milestones
from selectpfn.transfer import validate


def checksum(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def inspect_paths(z, profile):
    names = z.namelist()
    require(bool(names) and len(names) == len(set(names)), "Empty archive or duplicate names")
    require(
        len(names) <= 5000 and sum(i.file_size for i in z.infolist()) <= 8 * 1024**3, "Oversized archive"
    )
    for item in z.infolist():
        path = PurePosixPath(item.filename)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and "\\" not in item.filename
            and str(path) == item.filename
            and len(path.parts) == 4
            and not stat.S_ISLNK(item.external_attr >> 16)
            and item.file_size < 1024**3,
            f"Unexpected path {item.filename}",
        )
        domain, kind, folder, file = path.parts
        require(domain == profile or (domain, kind) == ("cloud-controls", "results"), "Mixed profile")
        require(bool(re.fullmatch(r"[a-z0-9_-]+", folder)), "Invalid folder")
        if kind == "checkpoints":
            require(folder in REGISTRY and domain == profile, f"Unexpected model {folder}")
            cfg = config(folder, **profile_options(profile, folder))
            allowed = {"latest.pt", "training.jsonl", "config.json", "performance.jsonl"}
            allowed.update(f"model-{i}.pt" for i in milestones(cfg))
            require(file in allowed, f"Unexpected checkpoint member {path}")
        else:
            require(
                kind == "results" and re.fullmatch(r"[a-z0-9_][a-z0-9._-]*\.jsonl?", file),
                f"Unexpected record {path}",
            )


def verify_run(folder, profile):
    name = folder.name
    cfg = json.loads((folder / "config.json").read_text())
    require(cfg == config(name, **profile_options(profile, name)), "Profile mismatch")
    rows = list(map(json.loads, (folder / "training.jsonl").read_text().splitlines()))
    verify_log(rows, cfg)
    verify_shapes(rows, cfg)
    last = rows[-1]
    require(last["step"] <= cfg["steps"], "Too many updates")
    log = {row["step"]: row for row in rows}
    states = {}
    heads = {}
    to_check = [(folder / f"model-{i}.pt", i, False) for i in milestones(cfg) if i <= last["step"]]
    if last["step"] != cfg["steps"] or (folder / "latest.pt").is_file():
        to_check.append((folder / "latest.pt", last["step"], True))
    require(
        {k.name for k, _, _ in to_check} == {f.name for f in folder.glob("*.pt")}, "Missing or extra model"
    )
    for file, step, training in to_check:
        state = validate(file.read_bytes(), profile, name, training)
        require(step in log, f"Missing log at {step}")
        require(all(log[step][k] == state[k] for k in ("cells", "tasks", "step")), "Counters differ")
        net = init_net(cfg)
        net.load_state_dict(state["model"])
        key = state_hash(net)
        require(key == heads.setdefault(step, key), "Different weights at a common update")
        states[file.name] = dict(
            sha256=checksum(file),
            step=step,
            model=key,
            optimizer_verified=training,
            train_seconds=state["train_seconds"],
            history=state["history"],
        )
        del state, net
    return dict(
        name=name,
        profile=profile,
        steps=cfg["steps"],
        last=last,
        complete=last["step"] == cfg["steps"],
        states=states,
        schedule_verified=True,
    ), heads


def audit_if_present(folder):
    if not any(f.stat().st_size for f in folder.glob("*/*.jsonl")):
        return dict(counters=dict(records=0), unique_benchmark_datasets=0, files=[])
    return audit(folder)


def verify_root(root, profile):
    main = root / profile
    runs = {}
    weights = {}
    for folder in sorted((main / "checkpoints").glob("*")):
        run, heads = verify_run(folder, profile)
        runs[folder.name] = run
        for step, h in heads.items():
            name = folder.name
            if name == "gp":
                name = (
                    "gp-25k"
                    if step == min(milestones(config("gp", **profile_options(profile, "gp"))))
                    else "gp-100k"
                )
            weights[name, step] = h
    for f in sorted((main / "results").glob("*/*.meta.json")):
        info = json.loads(f.read_text())
        if "sha256" not in info:
            continue
        label = (info["method"], info["step"])
        require(label in weights and weights[label] == info["sha256"], f"Unverified model at {f}")
        require(
            info["full_schedule"] == (profile == "paper" and info["step"] in milestones(info["config"])),
            f"Wrong training status at {f}",
        )
    models = audit_if_present(main / "results")
    controls = audit_if_present(root / "cloud-controls" / "results")
    require(runs or models["files"] or controls["files"], "No data or checkpoints in this snapshot")
    return dict(profile=profile, runs=runs, measurements=models, cpu_controls=controls)


def restore(archive, profile, expected, dest):
    archive = Path(archive)
    dest = Path(dest)
    require(profile in PROFILES, "Invalid profile")
    require(archive.stat().st_size <= 8 * 1024**3, "Oversized archive")
    calculated = checksum(archive)
    require(calculated == expected.strip().lower(), "Archive digest differs")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            inspect_paths(z, profile)
            for item in z.infolist():
                f = stage / item.filename
                f.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, f.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1024**2)
        report = verify_root(stage, profile)
        report["sha256"] = calculated
        report["files"] = {
            str(f.relative_to(stage)): checksum(f) for f in sorted(stage.rglob("*")) if f.is_file()
        }
        if dest.exists():
            if dest.is_symlink() or any(
                not (dest / key).is_file() or checksum(dest / key) != h
                for key, h in report["files"].items()
            ):
                raise FileExistsError(f"Different records at {dest}")
            require(
                {str(f.relative_to(dest)) for f in dest.rglob("*") if f.is_file()} == set(report["files"]),
                f"Extra files in {dest}",
            )
        else:
            os.replace(stage, dest)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--dest", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    default = f"studies-{args.profile}-{args.sha256[:12]}"
    dest = args.dest or Path("runs/colab") / default
    out = args.out or Path("output/verification") / f"{default}.json"
    report = restore(args.archive, args.profile, args.sha256, dest)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report["runs"].items():
        print(name, r["last"]["step"], "/", r["steps"], r["last"]["tasks"], "training tasks")
    print("Experiments", report["measurements"]["counters"])
    print("Concurrent controls", report["cpu_controls"]["counters"])
    print("Verified", len(report["files"]), "files", dest)
