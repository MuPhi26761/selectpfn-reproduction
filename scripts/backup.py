"""Verify an atomic Colab latest.pt and its associated live training log."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.check_colab import verify_log, verify_shapes
from selectpfn.transfer import pack, validate


def store(path, data):
    if path.is_file() and path.read_bytes() != data:
        raise FileExistsError(path)
    if not path.is_file():
        path.write_bytes(data)


def backup(path, log, profile, name):
    checkpoint = path.read_bytes()
    state = validate(checkpoint, profile, name)
    step = state["step"]
    cfg = state["config"]
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    verify_log(rows, cfg)
    verify_shapes(rows, cfg)
    from selectpfn.prior import batch_spec
    from selectpfn.train import schedule

    cells = tasks = 0
    for i in range(step):
        n, _, p, b = batch_spec(i, cfg)
        tasks += b
        cells += b * n * p * (2 if name == "knockoff" else 1)
    if (tasks, cells) != (state["tasks"], state["cells"]):
        raise ValueError("Checkpoint counters disagree with the deterministic schedule")
    prefix = [r for r in rows if r["step"] <= step]
    if not prefix or prefix[-1]["step"] > step or prefix[-1]["seconds"] > state["train_seconds"] + 0.1:
        raise ValueError("No compatible training log")
    previous = Path("runs/colab")
    verified = []
    for f in previous.glob(f"{name}-{profile}-*/{profile}/checkpoints/{name}/training.jsonl"):
        earlier = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        if earlier and earlier[-1]["step"] <= step:
            if prefix[: len(earlier)] != earlier:
                raise ValueError(f"Different history in {f}")
            verified.append(earlier[-1]["step"])
    title = f"{name}-{profile}-{step}"
    folder = Path("runs/colab/live-backup") / title
    folder.mkdir(exist_ok=True, parents=True)
    store(folder / "latest.pt", checkpoint)
    store(folder / "training.jsonl", ("".join(json.dumps(r) + "\n" for r in prefix)).encode())
    store(folder / "config.json", (json.dumps(cfg, indent=2) + "\n").encode())
    output = Path("output/checkpoints") / f"{title}.zip"
    manifest = pack(folder, output, profile, name)
    evidence = dict(
        profile=profile,
        name=name,
        step=step,
        tasks=tasks,
        cells=cells,
        lr=schedule(cfg, step - 1),
        train_seconds=state["train_seconds"],
        checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest(),
        last_logged_step=prefix[-1]["step"],
        earlier_segments_verified=sorted(verified),
        manifest=manifest,
        archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        note="Intermediate copy taken during training. Log ends at the last real entry at or before the snapshot.",
    )
    Path(f"output/verification/backup-{title}.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Verified", name, step, tasks, cells, prefix[-1]["step"], "previous", sorted(verified))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--profile", default="paper")
    p.add_argument("--name", default="main-0")
    a = p.parse_args()
    backup(a.checkpoint, a.log, a.profile, a.name)
