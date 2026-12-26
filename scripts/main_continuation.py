"""Continue the saved main model with smaller batches in an isolated directory.

This experimental schedule preserves all updates and all of the original
48,067-update prefix. Only the target batch size changes. It is explicitly
incompatible with both the paper and the balanced training profiles.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tempfile
import zipfile
from pathlib import Path

import torch

from scripts.check_colab import verify_log, verify_shapes
from selectpfn.prior import batch_spec
from selectpfn.train import atomic_torch, config, init_net, schedule, train
from selectpfn.transfer import validate

NAME = "main-0"
SPLIT = 48067
KIT = Path("output/colab/recover-main-0-paper-48067.zip")
KIT_HASH = "09847c4664c13fd6f0fb9691955c23ea605372d90cd5d15b95046fdbb65436cd"
WEIGHTS = "97b2054e502bf04ab4089d4d63e56e84fe74a8fe801171e45e898530ab149c2e"
LOG = "d25bc47d67c288dce339993efbed7eceee3b7cb07e373ebb379d5151b780d294"
DEST = Path("runs/smaller-batches/checkpoints/main-0")
PREFIX = dict(step=SPLIT, cells=16_823_762_160, tasks=7_174_052)


def specification():
    return {
        **config(NAME, cells=16_000),
        "full_batch_prefix": dict(**PREFIX, target_cells=350_000, checkpoint_sha256=WEIGHTS),
    }


def digest(data):
    return hashlib.sha256(data).hexdigest()


def initial(kit):
    raw = kit.read_bytes()
    if digest(raw) != KIT_HASH:
        raise ValueError("Use the saved 48,067-update recovery kit.")
    with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
        with zipfile.ZipFile(io.BytesIO(bundle.read("segment.zip"))) as segment:
            folder = "paper/checkpoints/main-0/"
            checkpoint = segment.read(folder + "latest.pt")
            log = segment.read(folder + "training.jsonl")
    if digest(checkpoint) != WEIGHTS or digest(log) != LOG:
        raise ValueError("Different main training prefix")
    state = validate(checkpoint, "paper", NAME)
    rows = [json.loads(line) for line in log.splitlines()]
    verify_log(rows, config(NAME))
    verify_shapes(rows, config(NAME))
    if any(state[k] != v or rows[-1][k] != v for k, v in PREFIX.items()):
        raise ValueError("Prefix counters do not agree")
    return state, log


def counts(upto):
    cfg = specification()
    tasks, cells = PREFIX["tasks"], PREFIX["cells"]
    if not SPLIT <= upto <= cfg["steps"]:
        raise ValueError("Unexpected update")
    for i in range(SPLIT, upto):
        n, _, p, batch = batch_spec(i, cfg)
        tasks += batch
        cells += n * p * batch
    return dict(step=upto, tasks=tasks, cells=cells)


def audit(folder, state=None):
    cfg = specification()
    checkpoint = folder / "latest.pt"
    if state is None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not (
        state["config"] == cfg
        and state["model_config"] == cfg["model"]
        and json.loads((folder / "config.json").read_text()) == cfg
        and SPLIT <= state["step"] <= cfg["steps"]
    ):
        raise ValueError("Inconsistent training settings")
    model = init_net(cfg)
    model.load_state_dict(state["model"], strict=True)
    for i, p in enumerate(model.parameters()):
        opt = state["optimizer"]["state"][i]
        if not torch.isfinite(p).all() or int(opt["step"]) != state["step"]:
            raise ValueError("Invalid optimizer or model")
        for k in ("exp_avg", "exp_avg_sq"):
            if p.shape != opt[k].shape or not torch.isfinite(opt[k]).all():
                raise ValueError("Invalid optimizer moment")
    log = (folder / "training.jsonl").read_bytes().splitlines(keepends=True)
    selected, rows = [], []
    for j, line in enumerate(log):
        if j == len(log) - 1 and not line.endswith(b"\n"):
            break
        row = json.loads(line)
        if row["step"] > state["step"]:
            break
        if row["step"] <= SPLIT:
            selected.append(line)
        rows.append(row)
    if digest(b"".join(selected)) != LOG:
        raise ValueError("Original training history changed")
    verify_log(rows, cfg)
    prev = PREFIX
    for row in rows[len(selected) :]:
        tasks, cells = prev["tasks"], prev["cells"]
        for index in range(prev["step"], row["step"]):
            n, _, p, bs = batch_spec(index, cfg)
            tasks += bs
            cells += n * p * bs
        if (tasks, cells) != (row["tasks"], row["cells"]) or not math.isclose(
            row["lr"], schedule(cfg, row["step"] - 1), rel_tol=1e-12
        ):
            raise ValueError("Continuation stream mismatch")
        prev = row
    if any(state[k] != rows[-1][k] for k in PREFIX):
        raise ValueError("Checkpoint does not end at the last committed update")
    if not math.isclose(rows[-1]["seconds"], state["train_seconds"], rel_tol=1e-12):
        raise ValueError("Inconsistent duration")
    if state["step"] > SPLIT and not any(h["first_step"] == SPLIT + 1 for h in state["history"]):
        raise ValueError("Missing continuation metadata")
    return dict(
        **{k: state[k] for k in PREFIX},
        prefix=cfg["full_batch_prefix"],
        target_cells=cfg["cells"],
        training_seconds=state["train_seconds"],
        full_schedule=False,
        complete=state["step"] == cfg["steps"],
        checkpoint_sha256=digest(checkpoint.read_bytes()),
        history=state["history"],
    )


def prepare(kit, dest):
    if dest.exists():
        return audit(dest)
    state, log = initial(kit)
    state["config"] = specification()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        root = Path(d) / "main-0"
        root.mkdir()
        (root / "training.jsonl").write_bytes(log)
        (root / "config.json").write_text(json.dumps(state["config"], indent=2) + "\n")
        atomic_torch(root / "latest.pt", state)
        checked = audit(root)
        root.rename(dest)
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path, default=KIT)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--device", choices=["mlx", "cuda", "cpu"], default="cpu")
    p.add_argument("--minutes", type=float, default=0, help="Zero validates the starting point only")
    p.add_argument("--until", type=int, default=80_000)
    p.add_argument("--proof", type=Path)
    a = p.parse_args()
    if not math.isfinite(a.minutes) or a.minutes < 0:
        p.error("Use a nonnegative time limit in minutes")
    torch.set_num_threads(1)
    print("Planned endpoint", counts(a.until), flush=True)
    checked = prepare(a.kit, a.dest)
    print("Verified starting point", {k: checked[k] for k in PREFIX}, flush=True)
    if a.minutes and checked["step"] < a.until and not (a.dest / "PAUSE").exists():
        train(
            specification(),
            a.dest,
            device=a.device,
            micro_cells=30_000,
            checkpoint_cells=50_000,
            workers=0,
            log_every=100,
            save_every=100,
            minutes=a.minutes,
            stop_after=a.until,
            precision="bf16" if a.device == "mlx" else "auto",
        )
        checked = audit(a.dest)
    if a.proof:
        a.proof.parent.mkdir(parents=True, exist_ok=True)
        a.proof.write_text(json.dumps(checked, indent=2) + "\n")
    print("Verified continuation", {k: checked[k] for k in PREFIX}, flush=True)


if __name__ == "__main__":
    main()
