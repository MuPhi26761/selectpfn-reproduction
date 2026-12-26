"""Local Metal path. Checkpoints use PyTorch parameter order and optimizer layout."""

import math
import time

import mlx.core as mx
import numpy as np
import torch

from .apple import bce, ce, to_torch, weights
from .power import paused
from .train import (
    batches,
    create_optimizer,
    init_net,
    load_run,
    phase,
    record,
    sample_numpy,
    sampling_state,
    schedule,
    write_checkpoint,
)


def export(net, w, m, v, step):
    to_torch(net, w)
    opt = create_optimizer(net, torch.device("cpu"))
    for name, p in net.named_parameters():
        opt.state[p] = {
            "step": torch.tensor(float(step)),
            "exp_avg": torch.from_numpy(np.array(m[name])),
            "exp_avg_sq": torch.from_numpy(np.array(v[name])),
        }
    return opt


def adamw(w, g, m, v, lr, t):
    norm = mx.sqrt(sum(mx.sum(x * x) for x in g.values()))
    clip = mx.minimum(1.0, 1.0 / (norm + 1.0e-6))
    eta = lr / (1.0 - 0.9**t)
    inv = (1.0 - 0.95**t) ** (-0.5)
    new_w, new_m, new_v = {}, {}, {}
    for k in w:
        u = clip * g[k]
        a = 0.9 * m[k] + 0.1 * u
        b = 0.95 * v[k] + 0.05 * (u * u)
        new_w[k] = (1.0 - lr * 0.01) * w[k] - eta * a / (mx.sqrt(b) * inv + 1.0e-8)
        new_m[k], new_v[k] = a, b
    return new_w, new_m, new_v, norm


update = mx.compile(adamw)


def train_apple(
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
):
    from .power import Duty
    from .train import gp_boundary

    mx.set_cache_limit(512 * 1024**2)
    if precision == "auto":
        precision = "bf16"
    if precision == "fp16":
        raise ValueError("Metal training uses bf16 or fp32")
    dtype = mx.bfloat16 if precision == "bf16" else mx.float32
    dest, prior = load_run(folder, cfg)
    net = init_net(cfg)
    model_cfg = net.cfg
    start = tasks = cells = 0
    elapsed = 0.0
    history = []
    if prior:
        net.load_state_dict(prior["model"])
        start, tasks, cells, elapsed, history = [
            prior[k] for k in ("step", "tasks", "cells", "train_seconds", "history")
        ]
    w = weights(net)
    m = {k: mx.zeros_like(x) for k, x in w.items()}
    v = {k: mx.zeros_like(x) for k, x in w.items()}
    if prior:
        for index, name in enumerate(w):
            state = prior["optimizer"]["state"].get(index)
            if state is not None:
                m[name] = mx.array(state["exp_avg"].numpy())
                v[name] = mx.array(state["exp_avg_sq"].numpy())
        del prior
    mx.eval(w, m, v)
    end = min(cfg["steps"], stop_after or cfg["steps"])
    if start >= end:
        return dest / "latest.pt"
    from .apple import CHUNK_CELLS, CHUNK_TRIGGER

    history.append(
        dict(
            device="mlx",
            hardware=mx.device_info()["device_name"],
            library="mlx " + str(mx.__version__),
            precision=precision,
            first_step=start + 1,
            micro_cells=micro_cells,
            checkpoint_cells=checkpoint_cells,
            attention_chunk=CHUNK_CELLS,
            attention_trigger=CHUNK_TRIGGER,
        )
    )
    print(cfg, history[-1], flush=True)
    stats = []
    duty = Duty()
    before = time.monotonic()
    streams = batches(cfg, start, end, workers)
    borders = net.bars.edges.numpy()
    try:
        for step, (x, y, labels, n) in streams:
            t, T = phase(cfg, step)
            if t == 0 and step > 0:
                m = {k: mx.zeros_like(a) for k, a in w.items()}
                v = {k: mx.zeros_like(a) for k, a in w.items()}
            lr = schedule(cfg, step)
            b, total, p = x.shape
            sampler = sampling_state(cfg, step, labels)
            chunk = min(b, max(1, micro_cells // (total * p)))
            gradients = None
            l1 = l2 = 0.0
            for lo in range(0, b, chunk):
                sl = slice(lo, lo + chunk)
                size = len(x[sl])
                scale = size / b
                # Resolve subsets between passes. This frees attention activations early.
                xx = mx.array(np.ascontiguousarray(x[sl, :n]))
                yy = mx.array(np.ascontiguousarray(y[sl, :n]))
                lab = mx.array(labels[sl])
                remat = bool(checkpoint_cells and size * n * (p + 1) >= checkpoint_cells)
                (ls, q), gs = mx.value_and_grad(lambda w: bce(w, model_cfg, xx, yy, lab, dtype, remat))(w)
                mx.eval(ls, q, gs)
                mask = sample_numpy(tuple(s[sl] for s in sampler), np.array(q))
                width = max(1, int(mask.sum(1).max()))
                ids = np.sort(np.where(mask, np.arange(p), p), axis=-1)[:, :width]
                valid = ids < p
                sub = np.take_along_axis(np.pad(x[sl], ((0, 0), (0, 0), (0, 1))), ids[:, None, :], axis=2)
                sub = mx.array(np.ascontiguousarray(sub))
                valid = mx.array(valid) if not valid.all() else None
                truth = y[sl, n:]
                idx = mx.array(np.searchsorted(borders, truth).astype(np.int32))
                tail = model_cfg.tail
                correction = np.where(
                    abs(truth) > model_cfg.bound,
                    math.log(tail * math.sqrt(math.pi / 2))
                    + 0.5 * ((abs(truth) - model_cfg.bound) / tail) ** 2,
                    math.log(net.bars.width),
                ).mean()
                cp = bool(checkpoint_cells and size * total * (width + 1) >= checkpoint_cells)
                lp, gp = mx.value_and_grad(lambda w: ce(w, model_cfg, sub, yy, valid, idx, dtype, cp))(w)
                gradients = {
                    k: scale * (gs[k] + gp[k]) + (0 if gradients is None else gradients[k]) for k in w
                }
                mx.eval(lp, gradients)
                l1 += scale * float(ls)
                l2 += scale * (float(lp) + float(correction))
            w, m, v, norm = update(w, gradients, m, v, mx.array(lr), mx.array(float(t + 1)))
            mx.eval(w, m, v, norm)
            if not math.isfinite(float(norm) + l1 + l2):
                raise FloatingPointError(f"Bad gradient/loss at {step}")
            tasks += b
            cells += x.size
            stats.append([l1, l2])
            done = step + 1
            power_stop = duty.finish_step()
            dt = time.monotonic() - before
            final = (minutes > 0 and dt >= minutes * 60) or done == end or paused(dest) or power_stop
            if done % log_every == 0 or final or done == start + 1:
                s, a = np.mean(stats, axis=0)
                stats.clear()
                record(dest, done, tasks, cells, elapsed + dt, s, a, lr, dt / (done - start), cfg["steps"])
                print(
                    f"Metal current {mx.get_active_memory() / 2**30:.2f} GiB, interval peak {mx.get_peak_memory() / 2**30:.2f} GiB",
                    flush=True,
                )
                mx.reset_peak_memory()
            if done % save_every == 0 or done == gp_boundary(cfg) or final:
                opt = export(net, w, m, v, t + 1)
                write_checkpoint(dest, net, cfg, done, tasks, cells, elapsed + dt, history, opt)
                del opt
            if final:
                break
    finally:
        streams.close()
    return dest / "latest.pt"
