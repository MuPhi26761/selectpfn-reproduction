"""Pack or import a single trusted, resumable model into a profile directory."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import torch

from .plan import PROFILES, profile_options
from .train import REGISTRY, config, create_optimizer, init_net, milestones, phase

LIMIT = 256 * 1024 * 1024


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate(raw, profile, name, training=True):
    if len(raw) > LIMIT:
        raise ValueError("Unexpected checkpoint size.")
    # Colab's file browser may reopen a changing path for successive chunks.
    # A hybrid file can deserialize even when its individual entries fail CRC.
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if (
                len(set(z.namelist())) != len(z.infolist())
                or sum(item.file_size for item in z.infolist()) > LIMIT
            ):
                raise ValueError("Invalid checkpoint members")
            broken = z.testzip()
            if broken is not None:
                raise ValueError(f"Checkpoint CRC failed for {broken}")
    except zipfile.BadZipFile as exc:
        raise ValueError("Incomplete checkpoint archive") from exc
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    desired = config(name, **profile_options(profile, name))
    if state["config"] != desired or state["model_config"] != desired["model"]:
        raise ValueError(f"Wrong model or settings. Expected {profile}/{name}.")
    model = init_net(desired)
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite parameters.")
    step = state["step"]
    if not 0 < step <= desired["steps"] or state["tasks"] < step or state["cells"] < state["tasks"]:
        raise ValueError("Invalid training counters.")
    if training:
        if not state.get("optimizer"):
            raise ValueError("Use latest.pt or a resume bundle with optimizer moments.")
        optimizer = create_optimizer(model, torch.device("cpu"))
        optimizer.load_state_dict(state["optimizer"])
        expected_step = phase(desired, step - 1)[0] + 1
        for p in model.parameters():
            opt = optimizer.state[p]
            if int(opt["step"]) != expected_step:
                raise ValueError("AdamW step mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                if p.shape != opt[key].shape or not torch.isfinite(opt[key]).all():
                    raise ValueError(f"Invalid {key} for input checkpoint")
    return state


def pack(source, output, profile, name):
    source, output = Path(source), Path(output)
    latest = (source / "latest.pt").read_bytes()
    state = validate(latest, profile, name)
    step = state["step"]
    entries = {"latest.pt": latest, "config.json": (json.dumps(state["config"], indent=2) + "\n").encode()}
    if (source / "training.jsonl").exists():
        # A concurrent trainer may be ahead of the last atomic checkpoint.
        rows = []
        with (source / "training.jsonl").open() as fp:
            for line in fp:
                if not line.endswith("\n"):
                    break
                if json.loads(line)["step"] <= step:
                    rows.append(line)
        entries["training.jsonl"] = "".join(rows).encode()
    for pos in milestones(state["config"]):
        if pos > step:
            continue
        f = source / f"model-{pos}.pt"
        data = f.read_bytes()
        model = validate(data, profile, name, False)
        if model["step"] != pos:
            raise ValueError(f"Incorrect milestone at {pos}")
        if pos == step and any(not torch.equal(p, model["model"][k]) for k, p in state["model"].items()):
            raise ValueError("Final model differs from saved training state.")
        entries[f.name] = data
    manifest = dict(
        version=1,
        profile=profile,
        run=name,
        step=step,
        cells=state["cells"],
        tasks=state["tasks"],
        sha256={k: digest(v) for k, v in sorted(entries.items())},
    )
    entries["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as archive:
        for key, data in sorted(entries.items()):
            archive.writestr(
                zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2
            )
    tmp.replace(output)
    checksum = digest(output.read_bytes())
    output.with_suffix(".sha256").write_text(f"{checksum}  {output.name}\n")
    print(output.name, profile, name, "update", step, "SHA-256", checksum)
    return manifest


def restore(archive, work, profile, name, sha256=None):
    """Only allow named project files. Leave existing runs untouched."""
    archive = Path(archive)
    if archive.stat().st_size > 2 * LIMIT:
        raise ValueError("Bundle too large")
    if sha256 and digest(archive.read_bytes()).lower() != sha256.lower().strip():
        raise ValueError("The supplied SHA-256 does not match the archive.")
    with zipfile.ZipFile(archive, "r") as z:
        names = z.namelist()
        if len(set(names)) != len(names) or "manifest.json" not in names:
            raise ValueError("Invalid bundle")
        if z.getinfo("manifest.json").file_size > 10000:
            raise ValueError("Manifest too large")
        manifest = json.loads(z.read("manifest.json"))
        if (manifest["version"], manifest["profile"], manifest["run"]) != (1, profile, name):
            raise ValueError("Choose the matching profile and model before importing.")
        allowed = {"latest.pt", "training.jsonl", "config.json"}
        allowed.update(
            f"model-{pos}.pt" for pos in milestones(config(name, **profile_options(profile, name)))
        )
        files = set(names) - {"manifest.json"}
        if files != set(manifest["sha256"]) or not files <= allowed:
            raise ValueError("Unexpected file name")
        if not {"latest.pt", "config.json"} <= files:
            raise ValueError("Missing training state or configuration")
        if any(z.getinfo(k).file_size > LIMIT for k in files):
            raise ValueError("Invalid checkpoint size")
        data = {k: z.read(k) for k in files}
    if any(digest(v) != manifest["sha256"][k] for k, v in data.items()):
        raise ValueError("Corrupt bundle content")
    state = validate(data["latest.pt"], profile, name)
    if any(manifest[k] != state[k] for k in ("step", "tasks", "cells")):
        raise ValueError("Unexpected counters")
    if state["config"] != json.loads(data["config.json"]):
        raise ValueError("Conflicting configuration")
    step = state["step"]
    if "training.jsonl" in data:
        steps = [json.loads(line)["step"] for line in data["training.jsonl"].splitlines()]
        if steps != sorted(set(steps)) or steps and (steps[0] < 1 or steps[-1] > step):
            raise ValueError("Invalid progress log.")
    required = milestones(state["config"])
    if {k for k in data if k.startswith("model-")} != {f"model-{s}.pt" for s in required if s <= step}:
        raise ValueError("Missing or unexpected inference weights")
    for pos in required:
        if pos > step:
            continue
        model = validate(data[f"model-{pos}.pt"], profile, name, False)
        if model["step"] != pos:
            raise ValueError("Milestone mismatch")
        if pos == step and any(not torch.equal(p, model["model"][k]) for k, p in state["model"].items()):
            raise ValueError("Inference parameters differ.")
    folder = Path(work) / profile / "checkpoints" / name
    if folder.exists():
        if all(
            (folder / k).is_file() and digest((folder / k).read_bytes()) == digest(v)
            for k, v in data.items()
        ):
            print("Already restored", folder, step)
            return folder
        if any(folder.iterdir()):
            raise FileExistsError(
                "A different checkpoint exists. Keep it and use a separate run directory."
            )
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="incoming-", dir=folder.parent) as temp:
        dest = Path(temp) / name
        dest.mkdir()
        for k, v in data.items():
            (dest / k).write_bytes(v)
        dest.replace(folder)
    print("Validated and restored", profile, name, "step", step, "to", folder)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "restore"))
    parser.add_argument("--profile", choices=list(PROFILES), required=True)
    parser.add_argument("--run", choices=list(REGISTRY), required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--work", default="runs", type=Path)
    parser.add_argument("--sha256")
    a = parser.parse_args()
    if a.action == "pack":
        if not a.source:
            parser.error("--source is required to pack")
        pack(a.source, a.archive, a.profile, a.run)
    else:
        restore(a.archive, a.work, a.profile, a.run, a.sha256)


if __name__ == "__main__":
    main()
