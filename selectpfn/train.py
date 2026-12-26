"""Resumable training for all variants in Sections 5 and 6. Run with python -m selectpfn.train."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import seed
from .model import ModelConfig, SelectPFN, device_for, native_bf16
from .power import paused
from .prior import Prior, task_batch

REGISTRY = {
    **{f"main-{i}": (128, 6, 4, 80000, i, Prior()) for i in range(3)},
    "large": (256, 8, 8, 120000, 0, Prior()),
    "ablation": (128, 6, 4, 80000, 0, Prior("ablation")),
    **{
        f"omega-{w:02d}-{s}": (128, 6, 4, 40000, s, Prior("sweep", w / 100))
        for w in (0, 1, 3, 12, 30)
        for s in range(2 if w else 1)
    },
    "knockoff": (256, 8, 8, 60000, 0, Prior("knockoff")),
    "gp": (128, 6, 4, 100000, 0, Prior("gp")),
    "gp-large": (256, 8, 8, 80000, 0, Prior("gp")),
}


def config(
    name,
    steps=None,
    cells=350000,
    max_p=500,
    max_rows=1000,
    max_tasks=0,
    width=None,
    layers=None,
    heads=None,
    run_seed=None,
):
    d, depth, h, nsteps, s, prior = REGISTRY[name]
    model = ModelConfig(width or d, layers or depth, heads or h)
    if cells < 1 or max_p < 5 or max_rows < 50 or (steps is not None and steps < 1):
        raise ValueError("Invalid training budget")
    return dict(
        name=name,
        steps=steps or nsteps,
        seed=s if run_seed is None else run_seed,
        model=asdict(model),
        prior=asdict(prior),
        cells=cells,
        max_p=max_p,
        max_rows=max_rows,
        max_tasks=max_tasks,
        lr=3e-4,
        version=1,
    )


def gp_boundary(cfg):
    """Split research and shortened GP schedules in the same 1:3 proportion."""
    if cfg["name"] == "gp" and cfg["steps"] > 12:
        return cfg["steps"] // 4
    return None


def milestones(cfg):
    first = gp_boundary(cfg)
    return [first, cfg["steps"]] if first else [cfg["steps"]]


def phase(cfg, step):
    split = gp_boundary(cfg)
    if split:
        return (step, split) if step < split else (step - split, cfg["steps"] - split)
    return step, cfg["steps"]


def schedule(cfg, step):
    t, T = phase(cfg, step)
    warm = max(1, round(0.02 * T))
    if t < warm:
        return cfg["lr"] * (t + 1) / warm
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, T - warm)))


def sampling_state(cfg, step, labels):
    """Use a separate deterministic stream so microbatching never changes which uniforms are used."""
    r = np.random.default_rng(seed("subsets", cfg["seed"], step))
    b, p = labels.shape
    u = r.random(b) * (1.0 if step >= cfg["steps"] * 0.1 else 0.7)
    masks = labels.copy()
    for i in np.flatnonzero((u >= 0.4) & (u < 0.7)):
        masks[i] &= r.random(p) > 0.1
        free = np.flatnonzero(~labels[i])
        k = min(len(free), r.poisson(1.0))
        if k:
            masks[i, r.choice(free, k, replace=False)] = True
    return masks, u >= 0.7, r.random((b, p)).astype(np.float32), r.random((b, p)).astype(np.float32)


def sample_numpy(state, q):
    forced, which, u, ties = state
    sampled = u < q
    for i in np.flatnonzero(sampled.sum(1) > 64):
        ids = np.flatnonzero(sampled[i])
        sampled[i, ids[np.argsort(ties[i, ids])[64:]]] = False
    return np.where(which[:, None], sampled, forced)


def sample_torch(state, logits):
    forced, which, u, ties = state
    sample = u < logits.detach().sigmoid()
    if sample.shape[-1] > 64:
        rank = ties.masked_fill(~sample, 2.0).topk(64, dim=1, largest=False).indices
        sample = sample & torch.zeros_like(sample).scatter_(1, rank, True)
    return torch.where(which[:, None], sample, forced)


def batches(cfg, start, end, workers):
    if workers < 1:
        for i in range(start, end):
            yield i, task_batch(i, cfg)
        return
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {}
        k = start
        try:
            for i in range(start, end):
                while k < min(i + 2 * workers, end):
                    futures[k] = pool.submit(task_batch, k, cfg)
                    k += 1
                yield i, futures.pop(i).result()
        finally:
            for job in futures.values():
                job.cancel()


def atomic_torch(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as file:
        torch.save(obj, file)
        file.flush()
        os.fsync(file.fileno())
    # Replace only after a complete write. A prior checkpoint survives disconnects.
    os.replace(tmp, path)


def init_net(cfg):
    torch.manual_seed(cfg["seed"])
    return SelectPFN(ModelConfig(**cfg["model"]))


def load_run(folder, cfg):
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "latest.pt"
    previous = None
    if file.exists():
        previous = torch.load(file, map_location="cpu", weights_only=True)
        if previous["config"] != cfg:
            raise ValueError("Checkpoint configuration differs. Use a new folder for a new experiment.")
    spec = dest / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != cfg:
        raise ValueError(f"{spec} belongs to another configuration")
    if not spec.exists():
        spec.write_text(json.dumps(cfg, indent=2) + "\n")
    # A disconnect can leave log entries newer than the last committed checkpoint.
    # Archive those entries separately so the active learning curve stays monotone.
    log = dest / "training.jsonl"
    if log.exists():
        step = 0 if previous is None else previous["step"]
        rows = log.read_text().splitlines()
        committed = []
        stale = []
        for i, line in enumerate(rows):
            try:
                valid = json.loads(line)["step"] <= step
            except json.JSONDecodeError:
                if i + 1 != len(rows):
                    raise
                valid = False
            (committed if valid else stale).append(line)
        if stale:
            with (dest / "interrupted.log").open("a") as out:
                out.write("\n".join(stale) + "\n")
            restored = dest / "training.partial"
            restored.write_text("".join(line + "\n" for line in committed))
            restored.replace(log)
    return dest, previous


def write_checkpoint(
    dest, net, cfg, completed, tasks, cells, seconds, history, optimizer=None, scaler=None, extra=None
):
    base = dict(
        model_config=cfg["model"],
        model=net.state_dict(),
        config=cfg,
        step=completed,
        tasks=tasks,
        cells=cells,
        train_seconds=seconds,
        history=history,
    )
    state = {
        **base,
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scaler": scaler.state_dict() if scaler else None,
    }
    if extra:
        state.update(extra)
    atomic_torch(dest / "latest.pt", state)
    if completed in milestones(cfg):
        atomic_torch(dest / f"model-{completed}.pt", base)
    elif (keep := int(os.environ.get("SELECTPFN_KEEP_EVERY", "0"))) > 0 and completed % keep == 0:
        atomic_torch(dest / f"probe-{completed}.pt", base)


def create_optimizer(net, device):
    return torch.optim.AdamW(
        net.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=device.type == "cuda"
    )


def step_losses(net, scaler, device, x, y, truth, n, samplers, chunk, dtype):
    """Accumulate the two pass gradients for one update, averaging over tasks."""
    b = len(x)
    losses = torch.zeros(2, device=device)
    for low in range(0, b, chunk):
        sl = slice(low, low + chunk)
        scale = len(x[sl]) / b
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = net.selection(x[sl, :n], y[sl, :n])
            sel = F.binary_cross_entropy_with_logits(logits, truth[sl].float())
        scaler.scale(sel * scale).backward()
        subset = sample_torch(tuple(a[sl] for a in samplers), logits)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = net.prediction(x[sl], y[sl, :n], subset)
            pred = net.bars.nll(logits, y[sl, n:]).mean()
        scaler.scale(pred * scale).backward()
        losses += torch.stack([sel.detach(), pred.detach()]) * scale
    return losses


def update_batch(net, optimizer, scaler, dev, x, y, truth, n, samplers, chunk, dtype):
    """Retry the same draws after an allocation or loss-scale failure.
    A skipped fp16 step must never advance the schedule or the dataset stream.
    """
    overflow = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        try:
            losses = step_losses(net, scaler, dev, x, y, truth, n, samplers, chunk, dtype)
        except torch.cuda.OutOfMemoryError:
            if dev.type != "cuda":
                raise
            if chunk > 1:
                chunk = max(1, chunk // 2)
            elif net.checkpoint_cells != 1:
                net.checkpoint_cells = 1
            elif net.offload_cells != 1:
                net.offload_cells = 1
                net.chunk_cells = 16000
            elif net.chunk_cells > 2000:
                net.chunk_cells //= 2
            else:
                raise
            print(
                f"Retrying unchanged update with {chunk} tasks per microbatch, checkpoint threshold {net.checkpoint_cells}, layer chunk {net.chunk_cells}",
                flush=True,
            )
        else:
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not torch.isfinite(norm):
                if not scaler.is_enabled() or overflow >= 12:
                    raise FloatingPointError("Nonfinite gradient norm after retries")
                # The attempt must be repeated with a smaller scale and zeroed gradients.
                scale = scaler.get_scale()
                scaler.update(new_scale=scale * 0.5)
                overflow += 1
                print(f"Retrying the same update at loss scale {scale * 0.5:g}", flush=True)
                continue
            if not torch.isfinite(losses).all():
                raise FloatingPointError("Nonfinite loss")
            scaler.step(optimizer)
            scaler.update()
            return losses
        # Drop the exception traceback and its intermediate tensors before retrying.
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def train(
    cfg,
    folder,
    device="auto",
    micro_cells=40000,
    checkpoint_cells=75000,
    workers=0,
    save_every=250,
    log_every=25,
    stop_after=0,
    minutes=0,
    precision="auto",
):
    if device == "mlx":
        from .train_apple import train_apple

        return train_apple(
            cfg,
            folder,
            micro_cells,
            checkpoint_cells,
            workers,
            save_every,
            log_every,
            stop_after,
            minutes,
            precision,
        )
    dev = device_for(device)
    if precision == "auto":
        precision = ("bf16" if native_bf16(dev) else "fp16") if dev.type == "cuda" else "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    if dev.type == "cpu" and dtype == torch.float16:
        raise ValueError("Use fp32 on CPU")
    dest, prior = load_run(folder, cfg)
    net = init_net(cfg).to(dev)
    net.checkpoint_cells = checkpoint_cells
    optimizer = create_optimizer(net, dev)
    scaler = torch.amp.GradScaler(dev.type, enabled=dtype == torch.float16)
    start = tasks = cells = 0
    elapsed = 0.0
    history = []
    if prior:
        net.load_state_dict(prior["model"])
        if prior.get("optimizer") is None:
            raise ValueError("Need a training checkpoint with optimizer state")
        optimizer.load_state_dict(prior["optimizer"])
        if prior.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(prior["scaler"])
        start, tasks, cells, elapsed, history = [
            prior[k] for k in ("step", "tasks", "cells", "train_seconds", "history")
        ]
        del prior
    end = min(cfg["steps"], stop_after or cfg["steps"])
    if start >= end:
        return dest / "latest.pt"
    history.append(
        dict(
            device=str(dev),
            hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.machine(),
            library="torch " + str(torch.__version__),
            precision=precision,
            first_step=start + 1,
            micro_cells=micro_cells,
        )
    )
    print(
        json.dumps(
            {"model": cfg["name"], "parameters": sum(p.numel() for p in net.parameters()), **history[-1]}
        ),
        flush=True,
    )
    before = time.monotonic()
    streams = batches(cfg, start, end, workers)
    stats = []
    try:
        for step, (x, y, labels, n) in streams:
            if phase(cfg, step)[0] == 0 and step > 0:
                optimizer = create_optimizer(net, dev)
            lr = schedule(cfg, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            b, total, p = x.shape

            def tensor(a):
                return torch.from_numpy(a).to(dev, non_blocking=True)

            data, target, truth = map(tensor, (x, y, labels))
            samplers = tuple(map(tensor, sampling_state(cfg, step, labels)))
            chunk = min(b, max(1, micro_cells // (total * p)))
            losses = update_batch(
                net, optimizer, scaler, dev, data, target, truth, n, samplers, chunk, dtype
            )
            tasks += b
            cells += x.size
            stats.append(losses)
            done = step + 1
            dt = time.monotonic() - before
            final = (minutes > 0 and dt >= minutes * 60) or done == end or paused(dest)
            if done % log_every == 0 or final or done == start + 1:
                s, a = torch.stack(stats).mean(0).tolist()
                if not math.isfinite(s + a):
                    raise FloatingPointError(f"Nonfinite loss at step {done}")
                stats.clear()
                record(dest, done, tasks, cells, elapsed + dt, s, a, lr, dt / (done - start), cfg["steps"])
            if done % save_every == 0 or done == gp_boundary(cfg) or final:
                write_checkpoint(
                    dest, net, cfg, done, tasks, cells, elapsed + dt, history, optimizer, scaler
                )
            if final:
                break
    finally:
        streams.close()
    return dest / "latest.pt"


def record(dest, step, tasks, cells, seconds, sel, pred, lr, sper, total):
    row = dict(
        step=step,
        tasks=tasks,
        cells=cells,
        seconds=seconds,
        selection_bce=sel,
        prediction_nll=pred,
        lr=lr,
        seconds_per_step=sper,
    )
    with (dest / "training.jsonl").open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")
    print(
        f"{step}/{total}  tasks {tasks}  BCE {sel:.4f}  NLL {pred:.4f}  {sper:.3f}s/step  {(total - step) * sper / 3600:.2f}h left",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=REGISTRY)
    parser.add_argument("--folder")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--minutes", type=float, default=0)
    for k, v in dict(
        steps=None,
        cells=350000,
        max_p=500,
        max_rows=1000,
        max_tasks=0,
        width=None,
        layers=None,
        heads=None,
        run_seed=None,
        micro_cells=40000,
        checkpoint_cells=75000,
        workers=0,
        save_every=250,
        log_every=25,
        stop_after=0,
    ).items():
        parser.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    args = vars(parser.parse_args())
    cfg = config(
        **{
            k: args.pop(k)
            for k in (
                "name",
                "steps",
                "cells",
                "max_p",
                "max_rows",
                "max_tasks",
                "width",
                "layers",
                "heads",
                "run_seed",
            )
        }
    )
    folder = args.pop("folder") or str(Path("checkpoints") / cfg["name"])
    train(cfg, folder, **args)


if __name__ == "__main__":
    main()
