"""Time-limited Google Colab training with adaptive memory and optional CPU baselines.

Call from the notebook setup with run_python("scripts/colab_segment.py", ...).
The same selectpfn.train implementation, optimizer and configuration are used.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def available_cpus():
    try:
        cap = len(os.sched_getaffinity(0))
    except AttributeError:
        cap = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cap = min(cap, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return cap


def ledger_count(path):
    if not path.is_file():
        return 0
    with path.open("rb") as f:
        return sum(line.endswith(b"\n") for line in f)


def memory_gates(width, layers, vram_gb):
    """The activation budget scales with depth, width and GPU memory."""
    scale = vram_gb / 40 * 128 / width
    return max(12000, round(420000 * scale * 6 / layers)), max(80000, round(845000 * scale))


def start_cpu(slot, jobs, root, deadline):
    if jobs < 1:
        return
    root.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    log = root / f"{slot}.log"

    def run(*cmd):
        with log.open("a", buffering=1) as out:
            print(" ".join(map(str, cmd)), file=out)
            result = subprocess.run(
                [sys.executable, "-u", *map(str, cmd)], env=env, stdout=out, stderr=subprocess.STDOUT
            )
        if result.returncode:
            print(f"CPU {slot} stopped, code {result.returncode}", log.read_text()[-650:], flush=True)
            return False
        return True

    if slot in ("lassonet", "trees", "linear"):
        need = {"lassonet": "lassonet", "trees": "bart,dart", "linear": "lasso,scad,mcp,enet"}[slot]
        if not run("scripts/colab_deps.py", "--stage", "baselines", "--methods", need):
            return
    studies = {
        "lassonet": [("response", "lassonet"), ("known", "lassonet"), ("main", "lassonet")],
        "rf": [("knockoff", "rf")],
        "trees": [("low", "bart,dart"), ("known", "bart,dart"), ("main", "bart,dart")],
        "linear": [
            ("low", "lasso"),
            ("known", "lasso,scad"),
            ("response", "lasso,scad"),
            ("main", "lasso,enet,scad,mcp"),
        ],
        "native": [("main", "gpard"), ("main", "group"), ("main", "sparse")],
        "exact": [("gp", "gp")],
    }[slot]
    for study, methods in studies:
        remaining = (deadline - time.monotonic()) / 60
        if remaining < 0.1:
            break
        if slot == "rf":
            cmd = ["-m", "selectpfn.evaluate", "--method", "rf", "--study", "knockoff"]
        elif slot == "exact":
            cmd = ["-m", "selectpfn.numerics", "gp"]
        else:
            cmd = ["-m", "selectpfn.bench", "--study", study, "--methods", methods]
        if not run(*cmd, "--root", root / "results", "--jobs", jobs, "--minutes", remaining):
            break
        print(
            "CPU",
            study,
            methods,
            ledger_count(
                root
                / "results"
                / ("numerics" if slot == "exact" else study)
                / (methods.split(",")[0] + ".jsonl")
            ),
            flush=True,
        )


def attach_profile(train, destination, checkpoint, offload, enabled):
    import torch

    original_init = train.init_net
    original_update = train.update_batch
    original_record = train.record
    original_batches = train.batches
    times = dict(gpu_s=0.0, data_wait_s=0.0, updates=0, grad_splits=0)
    capture = torch.cuda.is_available() and enabled

    def init(cfg):
        net = original_init(cfg)
        net.offload_cells = offload
        return net

    def batches(*args, **kwargs):
        generator = original_batches(*args, **kwargs)
        try:
            while True:
                begin = time.monotonic()
                try:
                    value = next(generator)
                except StopIteration:
                    break
                times["data_wait_s"] += time.monotonic() - begin
                yield value
        finally:
            generator.close()

    def update(*args, **kwargs):
        b = args[4].size(0)
        times["grad_splits"] += (b - 1) // args[9]
        start = time.monotonic()
        result = original_update(*args, **kwargs)
        # update_batch checks finite gradients on device, which synchronizes.
        times["gpu_s"] += time.monotonic() - start
        times["updates"] += 1
        return result

    def record(*args, **kwargs):
        original_record(*args, **kwargs)
        n = times["updates"]
        if not n:
            return
        peak = torch.cuda.max_memory_allocated() / 1e9 if capture else 0
        if capture:
            torch.cuda.reset_peak_memory_stats()
        profile = dict(
            step=args[1],
            compute_s=times["gpu_s"] / n,
            wait_s=times["data_wait_s"] / n,
            peak_gb=peak,
            updates=n,
            additional_splits=times["grad_splits"],
            checkpoint_cells=checkpoint,
            offload_cells=offload,
        )
        print(
            f"Profile {args[1]} | compute {profile['compute_s']:.3f}s | wait {profile['wait_s']:.3f}s | peak {peak:.1f} GB | additional splits {profile['additional_splits']}",
            flush=True,
        )
        with (destination / "performance.jsonl").open("a") as out:
            out.write(json.dumps(profile, allow_nan=False) + "\n")
        times.update(gpu_s=0.0, data_wait_s=0.0, updates=0, grad_splits=0)

    train.init_net = init
    train.record = record
    train.batches = batches
    train.update_batch = update


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--run", default="main-0")
    p.add_argument("--profile", default="paper")
    p.add_argument("--minutes", default=20.0, type=float)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--micro-cells", type=int, default=380000)
    p.add_argument("--checkpoint-cells", type=int)
    p.add_argument("--offload-cells", type=int)
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--controls", default="", help="Comma-separated slot=jobs groups, for example lassonet=3,rf=2."
    )
    p.add_argument("--memory", action="store_true", help="Use expandable CUDA segments if supported.")
    a = p.parse_args()
    if a.minutes <= 0 or a.workers < 0 or min(a.log_every, a.save_every, a.micro_cells) < 1:
        raise ValueError("Invalid training budget")
    if a.memory:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch

    from selectpfn import train
    from selectpfn.plan import profile_options

    cfg = train.config(a.run, **profile_options(a.profile, a.run))
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9 if a.device == "cuda" else 0
    dest = a.work / a.profile / "checkpoints" / a.run
    dest.mkdir(parents=True, exist_ok=True)
    ckpt, off = memory_gates(cfg["model"]["width"], cfg["model"]["layers"], mem)
    ckpt = a.checkpoint_cells if a.checkpoint_cells is not None else ckpt
    off = a.offload_cells if a.offload_cells is not None else off
    controls = {k: int(v) for k, v in (s.split("=") for s in a.controls.split(",") if s)}
    cap = available_cpus()
    if len(set(controls) & {"linear", "trees"}) > 1:
        raise ValueError("Prepare the R packages in a single CPU group first")
    if any(v < 1 for v in controls.values()):
        raise ValueError("Invalid workers")
    total = a.workers + sum(controls.values())
    print(
        f"CPU capacity {cap}, requested workers {total}, VRAM {mem:.2f} GB, checkpoint {ckpt}, offload {off}",
        flush=True,
    )
    if controls and total > max(cap - 1, 1):
        print(
            f"Reserving CPU for training. Concurrent controls skipped on this {cap}-CPU host.", flush=True
        )
        controls = {}
    attach_profile(train, dest, ckpt, off, a.device == "cuda")
    start = time.monotonic()
    stop = start + 60 * a.minutes
    with ThreadPoolExecutor(max(1, len(controls))) as extra:
        jobs = [extra.submit(start_cpu, k, n, a.work / "cloud-controls", stop) for k, n in controls.items()]
        train.train(
            cfg,
            dest,
            device=a.device,
            micro_cells=a.micro_cells,
            checkpoint_cells=ckpt,
            workers=a.workers,
            save_every=a.save_every,
            log_every=a.log_every,
            minutes=a.minutes,
            stop_after=a.stop_after,
        )
        for job in jobs:
            job.result()
    print(f"Segment completed after {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
