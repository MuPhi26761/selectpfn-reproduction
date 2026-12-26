"""Paired, throwaway SelectPFN trials on a restored main-0 GPU checkpoint.

This module cannot write a production checkpoint. The production launcher lives
in a different script and uses a fresh process after the benchmark.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from selectpfn import train
from selectpfn.prior import batch_spec

# Zero-based task indices, fixed without reference to model outputs.
PHASE2 = tuple(range(48067, 48079))
# One of 36 timed updates must cross the microbatch boundary. In the remaining
# schedule 983 / 31,933 do. The nearest later such step was fixed from shape only.
PHASE3 = tuple(range(53334, 53346)) + tuple(range(69500, 69511)) + (69548,)
STRESS = (53936, 58838, 53915, 59281)
SPLIT = 380_000
UNSPLIT = 520_000
REFERENCE = "auto"
T4_CANDIDATES = ("auto", "cache", "efficient_short", "native_ln", "wide", "no_slice")
CANDIDATES = ("auto", "flash", "efficient_short", "native_ln", "wide", "no_slice", "compiled_mlp")
L4_CANDIDATES = (
    "auto",
    "cache",
    "flash",
    "efficient_short",
    "native_ln",
    "wide",
    "no_slice",
    "compiled_mlp",
)
THRESHOLDS = dict(selection=0.001, prediction=0.005, rel_grad=0.025, rel_update=0.05, mask_changes=0)
ORIGINAL_SDPA = F.scaled_dot_product_attention
COMPILED = None


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def as_variant(name):
    flags = frozenset(name.split("+"))
    if (
        not flags.issubset(L4_CANDIDATES)
        or len(flags) != len(name.split("+"))
        or {"flash", "efficient_short"} <= flags
    ):
        raise ValueError("Unknown or conflicting benchmark options")
    return flags


def micro_limit(name, target="A100"):
    if target == "T4":
        return 225000 if "wide" in as_variant(name) else 147000
    return UNSPLIT if "wide" in as_variant(name) else SPLIT


def activation_limits(name, gates, target="A100"):
    """Keep most selection activations on L4. Very large tables still recompute blocks."""
    checkpoint, offload = gates
    if "cache" in as_variant(name):
        checkpoint = min(offload, max(checkpoint, 226000 if target == "T4" else 388000))
    return checkpoint, offload


def accelerator(name):
    if "RTX PRO 6000" in name.upper():
        return "G4"
    for gpu in ("A100", "L4", "T4"):
        if gpu in name.split() or (gpu == "A100" and "A100-" in name):
            return gpu
    raise RuntimeError(f"Unvalidated GPU: {name}")


def require_gpu(target, info):
    if accelerator(info["name"]) != target:
        raise RuntimeError(f"Expected {target}, got {info['name']}")
    if target == "T4":
        if info["capability"] != [7, 5] or info["memory_gb"] < 14:
            raise RuntimeError("Unexpected T4 device or memory capacity")
        return
    if info["capability"][0] < 8:
        raise RuntimeError(f"Expected {target} with native BF16")
    if target == "G4" and (info["capability"][0] < 10 or info["memory_gb"] < 20):
        raise RuntimeError("Unexpected G4 device or memory capacity")
    if target == "L4" and (info["capability"] != [8, 9] or info["memory_gb"] < 22):
        raise RuntimeError("Unexpected L4 device or memory capacity")


def _mlp_fn(x, w, b, a, ab, z, zb):
    x = F.layer_norm(x, (128,), w, b, 1e-5)
    return F.linear(F.gelu(F.linear(x, a, ab)), z, zb)


def configure(net, name):
    """Only change kernel dispatch and tensor scheduling, never registered parameters."""
    global COMPILED
    flags = as_variant(name)
    if "no_slice" in flags:
        # On the selection pass K,V already contain exactly the n context rows.
        # Removing a full-length slice also removes the matching backward copy.
        # Prediction still needs to exclude the query rows from the keys/values.
        for block in net.blocks:
            fn = block.rows.forward

            def row_attention(x, context=None, mask=None, chunk_cells=0, fn=fn):
                stop = None if context == x.size(2) else context
                return fn(x, context=stop, mask=mask, chunk_cells=chunk_cells)

            block.rows.forward = row_attention
    if "compiled_mlp" in flags:
        if COMPILED is None:
            import torch._inductor.config as config

            config.compile_threads = 1
            COMPILED = torch.compile(_mlp_fn, fullgraph=True, dynamic=True, backend="inductor")
        for block in net.blocks:
            seq = block.mlp

            def mlp(x, seq=seq):
                return COMPILED(
                    x.reshape(-1, 128),
                    seq[0].weight,
                    seq[0].bias,
                    seq[1].weight,
                    seq[1].bias,
                    seq[3].weight,
                    seq[3].bias,
                ).reshape_as(x)

            seq.forward = mlp
    if "native_ln" in flags:
        # Keep fp32 coefficients and BF16 input/output in the existing blocks.
        for layer in net.blocks.modules():
            if isinstance(layer, torch.nn.LayerNorm):
                original = layer.forward

                def normalize(x, original=original):
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        return original(x)

                layer.forward = normalize
    return net


@contextlib.contextmanager
def attention(name):
    flags = as_variant(name)
    counts = collections.Counter()
    if not ("flash" in flags or "efficient_short" in flags):
        yield counts
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def dispatch(q, k, v, attn_mask=None, *args, **kwargs):
        if attn_mask is not None:
            counts["masked_default"] += 1
            return ORIGINAL_SDPA(q, k, v, attn_mask, *args, **kwargs)
        if "flash" in flags:
            engine = SDPBackend.FLASH_ATTENTION
        elif q.size(-2) <= 64:
            engine = SDPBackend.EFFICIENT_ATTENTION
        else:
            counts["unmasked_default"] += 1
            return ORIGINAL_SDPA(q, k, v, None, *args, **kwargs)
        with sdpa_kernel([engine]):
            result = ORIGINAL_SDPA(q, k, v, None, *args, **kwargs)
        counts[str(engine)] += 1
        return result

    saved = F.scaled_dot_product_attention
    try:
        F.scaled_dot_product_attention = dispatch
        yield counts
    finally:
        F.scaled_dot_product_attention = saved


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def prepare(step, cfg, batch):
    x, y, labels, n = batch
    shapes = batch_spec(step, cfg)
    if (x.shape[1], n, x.shape[2], x.shape[0]) != shapes:
        raise ValueError("Shape stream diverged")
    samplers = train.sampling_state(cfg, step, labels)
    h = hashlib.sha256()
    h.update(json.dumps([step, shapes]).encode())
    for part in (x, y, labels, *samplers):
        h.update(np.ascontiguousarray(part).tobytes())
    return (step, x, y, labels, n, samplers, h.hexdigest())


def one_update(net, opt, scaler, dev, cfg, case, variant, capture=False):
    step, x, y, labels, n, samplers, digest = case
    b, rows, p = x.shape

    def move(value):
        return torch.from_numpy(value).to(dev, non_blocking=True)

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    if scaler.is_enabled():
        dtype = torch.float16
    lr = train.schedule(cfg, step)
    for group in opt.param_groups:
        group["lr"] = lr
    num = min(b, max(1, micro_limit(variant, net.benchmark_gpu) // (rows * p)))
    tape = []
    old = train.sample_torch
    if capture:

        def traced(state, logits):
            mask = old(state, logits)
            tape.append(mask.detach())
            return mask

        train.sample_torch = traced
    try:
        sync(dev)
        start = time.perf_counter()
        losses = train.update_batch(
            net, opt, scaler, dev, move(x), move(y), move(labels), n, tuple(map(move, samplers)), num, dtype
        )
        sync(dev)
        seconds = time.perf_counter() - start
    finally:
        train.sample_torch = old
    record = dict(
        step=step + 1,
        rows=rows,
        context=n,
        p=p,
        b=b,
        cells=int(x.size),
        partitions=math.ceil(b / num),
        seconds=seconds,
        lr=lr,
        selection=float(losses[0]),
        prediction=float(losses[1]),
        case_sha256=digest,
    )
    if not capture:
        return record, None
    grads = torch.cat([p.grad.detach().flatten() for p in net.parameters()])
    data = torch.cat([p.detach().flatten() for p in net.parameters()])
    if not torch.isfinite(grads).all() or not torch.isfinite(data).all():
        raise ValueError("Nonfinite weights or gradients")
    # A loss-scale retry reuses the same tasks. Only the successful attempt
    # contributes to the optimizer and its last b masks enter the comparison.
    return record, (torch.cat(tape)[-b:].cpu(), grads.cpu(), data.cpu())


def compare(test, ref):
    row, (mask, grad, weight) = test
    original, (omask, ograd, oweight) = ref
    assert row["case_sha256"] == original["case_sha256"] and row["lr"] == original["lr"]

    def rel(u, v):
        return float((u - v).norm() / v.norm().clamp(min=1.0e-12))

    return dict(
        step=row["step"],
        selection=abs(row["selection"] - original["selection"]),
        prediction=abs(row["prediction"] - original["prediction"]),
        rel_grad=rel(grad, ograd),
        rel_update=rel(weight, oweight),
        max_update_difference=float((weight - oweight).abs().max()),
        mask_changes=int((mask != omask).sum()),
        mask_size=mask.numel(),
    )


def summary(diffs):
    if not diffs:
        raise ValueError("Empty fidelity check")
    maxima = {key: max(row[key] for row in diffs) for key in THRESHOLDS}
    accepted = all(math.isfinite(v) and v <= THRESHOLDS[k] for k, v in maxima.items())
    return dict(maxima=maxima, accepted=accepted, checks=diffs)


def make_components(state, dev, name, gates):
    net = configure(train.init_net(state["config"]), name).to(dev)
    target = accelerator(torch.cuda.get_device_name(dev)) if dev.type == "cuda" else "cpu"
    net.benchmark_gpu = target
    net.checkpoint_cells, net.offload_cells = activation_limits(name, gates, target)
    opt = train.create_optimizer(net, dev)
    scaler = torch.amp.GradScaler(dev.type, enabled=target == "T4")
    if scaler.is_enabled():
        scaler.load_state_dict(state["scaler"])
    return net, opt, scaler


def reset(state, net, opt):
    opt.zero_grad(set_to_none=True)
    net.load_state_dict(state["model"])
    # PyTorch load_state_dict can alias source tensors on a matching device.
    opt.load_state_dict(copy.deepcopy(state["optimizer"]))


def isolated_checks(state, dev, name, gates, cases):
    net, opt, scaler = make_components(state, dev, name, gates)
    initial = torch.cat([state["model"][k].flatten() for k, p in net.named_parameters()])
    out = []
    with attention(name) as ops:
        for case in cases:
            reset(state, net, opt)
            if scaler.is_enabled():
                scaler.load_state_dict(state["scaler"])
            row, (mask, grad, weight) = one_update(net, opt, scaler, dev, state["config"], case, name, True)
            out.append((row, (mask, grad, weight - initial)))
    return out, dict(ops)


def rate(records):
    return len(records) / sum(r["seconds"] for r in records)


def scored(reference, trial):
    # Pair the exact same shapes within each timing round. Use total wall duration.
    r = {(t["round"], t["step"]): t for t in reference}
    x = {(t["round"], t["step"]): t for t in trial}
    if set(r) != set(x) or len(r) != len(reference) or len(x) != len(trial) or not r:
        raise ValueError("Inconsistent timing panel")
    for k in r:
        if any(x[k][v] != r[k][v] for v in ("case_sha256", "lr", "cells", "b")):
            raise ValueError("Unpaired throughput observations")

    def ratio(a):
        return sum(r[k]["seconds"] for k in a) / sum(x[k]["seconds"] for k in a)

    out = dict(
        speedup=ratio(list(r)),
        updates_hour=3600 * rate(trial),
        per_round=[ratio([k for k in r if k[0] == j]) for j in sorted({s[0] for s in r})],
    )
    for phase, low, high in [(2, 26667, 53334), (3, 53334, 80000)]:
        use = [k for k in r if low <= k[1] - 1 < high]
        if use:
            out[f"phase{phase}"] = ratio(use)
    return out


def measured(state, dev, name, gates, panel, round_id, deadline):
    net, opt, scaler = make_components(state, dev, name, gates)
    reset(state, net, opt)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = []
    with attention(name):
        for v in panel:
            if time.monotonic() > deadline:
                raise TimeoutError("Benchmark time ceiling")
            observation, _ = one_update(net, opt, scaler, dev, state["config"], v, name)
            out.append(dict(observation, round=round_id))
    return out, (torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0)


def cuda_info():
    name = torch.cuda.get_device_name(0)
    return dict(
        name=name,
        capability=list(torch.cuda.get_device_capability(0)),
        memory_gb=torch.cuda.get_device_properties(0).total_memory / 1e9,
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
        efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cudnn_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
        precision="fp16" if accelerator(name) == "T4" else "bf16",
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )


def profile_ops(state, dev, gates, example):
    net, opt, scaler = make_components(state, dev, REFERENCE, gates)
    reset(state, net, opt)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        one_update(net, opt, scaler, dev, state["config"], example, REFERENCE)
    return {
        k.key: int(k.count)
        for k in prof.key_averages()
        if ("scaled_dot_product" in k.key or "attention" in k.key or "adamw" in k.key)
    }


def select(report):
    usable = []
    for name, trial in report["variants"].items():
        if name == REFERENCE or trial.get("error") or not trial.get("fidelity", {}).get("accepted"):
            continue
        timing = trial.get("timing", {})
        if not timing or len(timing.get("per_round", [])) < 2:
            continue
        if (
            timing["speedup"] >= 1.03
            and min(timing["per_round"]) > 1.0
            and timing.get("phase3", 0) >= 1.0
            and timing.get("phase2", 0) >= 0.95
            and trial["peak_gb"] < 0.90 * report["gpu"]["memory_gb"]
        ):
            usable.append((timing["speedup"], name))
    return max(usable)[1] if usable else REFERENCE


def clean_cuda(dev):
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def run_trials(state, dev, gates, info, target, seconds=850, workers=5, verify_cpu=False):
    begin = time.monotonic()
    deadline = begin + seconds
    cfg = state["config"]
    device = "cpu" if verify_cpu else accelerator(info["name"])
    if verify_cpu:
        ids = [0, 1, 2, 3]
        samples = [0, 1, 2]
        probes = [0, 3]
        candidates = ["auto", "wide"]
    else:
        assert state["step"] == 48067 and cfg == train.config("main-0")
        ids = list(PHASE2 + PHASE3 + STRESS)
        samples = list(PHASE2 + PHASE3)
        probes = [48067, 48072, 48073, 53337, 53341, 53342, 69504, 69506, *STRESS]
        candidates = list(
            T4_CANDIDATES if device == "T4" else L4_CANDIDATES if info["memory_gb"] < 37 else CANDIDATES
        )
    print(
        "Preparing",
        len(ids),
        "unchanged task batches,",
        len(probes),
        "paired numerical checks.",
        flush=True,
    )
    import concurrent.futures
    import multiprocessing as mp

    if workers:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            futures = {i: pool.submit(train.task_batch, i, cfg) for i in ids}
            cases = {i: prepare(i, cfg, futures.pop(i).result()) for i in ids}
    else:
        cases = {i: prepare(i, cfg, train.task_batch(i, cfg)) for i in ids}
    probe_cases = [cases[i] for i in probes]
    report = dict(
        version=1,
        gpu=info,
        base_step=state["step"],
        config=cfg,
        limits=THRESHOLDS,
        checkpoint_gates=gates,
        source_sha256=file_sha(__file__),
        train_sha256=file_sha(train.__file__),
        generation_s=time.monotonic() - begin,
        input_hashes={str(i + 1): v[-1] for i, v in cases.items()},
        variants={},
    )

    def save():
        report["duration_s"] = time.monotonic() - begin
        write_json(target, report)

    def check(name, reference):
        started = time.monotonic()
        item = report["variants"][name] = dict(
            micro_cells=micro_limit(name, device),
            activation_limits=list(activation_limits(name, gates, device)),
        )
        try:
            clean_cuda(dev)
            trials, counts = isolated_checks(state, dev, name, gates, probe_cases)
            item["dispatch"] = counts
            if reference is None:
                reference = trials
                repeat, _ = isolated_checks(state, dev, name, gates, probe_cases)
                item["repeat"] = summary([compare(a, b) for a, b in zip(repeat, reference, strict=True)])
                if not verify_cpu:
                    try:
                        item["default_ops"] = profile_ops(state, dev, gates, cases[48067])
                    except Exception as err:
                        item["profiler_note"] = str(err)[:350]
            item["fidelity"] = summary([compare(a, b) for a, b in zip(trials, reference, strict=True)])
            item["isolated"] = [x[0] for x in trials]
            print(
                name,
                "accuracy",
                item["fidelity"]["maxima"],
                "accepted",
                item["fidelity"]["accepted"],
                "first call",
                round(trials[0][0]["seconds"], 3),
                "s",
                flush=True,
            )
            return reference
        except Exception as exc:
            item["error"] = type(exc).__name__ + ": " + str(exc)[:650]
            print(name, "failed", item["error"], flush=True)
            if name == REFERENCE:
                raise
            return reference
        finally:
            item["check_duration_s"] = time.monotonic() - started
            save()

    ref = None
    for name in candidates:
        if time.monotonic() > deadline - 40 and not verify_cpu:
            break
        ref = check(name, ref)
    if ref is None:
        raise RuntimeError("Missing reference measurements")
    if not verify_cpu:
        # Combine only empirically accurate candidates, before running the timed hold-out.
        keep = []
        for name, v in report["variants"].items():
            if name == REFERENCE or not v.get("fidelity", {}).get("accepted"):
                continue
            if (
                name == "wide"
                or sum(r["seconds"] for r in v["isolated"][1:])
                < sum(r[0]["seconds"] for r in ref[1:]) * 0.99
            ):
                if name == "efficient_short" and "flash" in keep:
                    keep.remove("flash")
                if name == "compiled_mlp" and "native_ln" in keep:
                    keep.remove("native_ln")
                keep.append(name)
        if len(keep) > 1 and time.monotonic() < deadline - 160:
            combined = "+".join(keep)
            check(combined, ref)
    del ref
    # Identical sequence per variant. Reverse evaluation order in round two.
    names = [n for n, v in report["variants"].items() if not v.get("error")]
    for name in names:
        report["variants"][name].update(records=[], peak_gb=0.0)
    for iteration in range(2):
        order = names if iteration == 0 else list(reversed(names))
        panel = [cases[i] for i in samples]
        for name in order:
            item = report["variants"][name]
            if item.get("error") or time.monotonic() > deadline - 10:
                continue
            try:
                clean_cuda(dev)
                # Prime the allocator before measurement, always using a discarded copy.
                measured(state, dev, name, gates, probe_cases[:2], -1, deadline)
                observations, peak = measured(state, dev, name, gates, panel, iteration, deadline)
                item["records"].extend(observations)
                item["peak_gb"] = max(item["peak_gb"], peak)
                print(
                    "Round",
                    iteration + 1,
                    name,
                    round(3600 * rate(observations)),
                    "steps/h,",
                    round(peak, 2),
                    "GB peak.",
                    flush=True,
                )
            except Exception as exc:
                item["error"] = type(exc).__name__ + ": " + str(exc)[:400]
                print("Skipping", name, item["error"], flush=True)
                if name == REFERENCE:
                    raise
            save()
    base = report["variants"][REFERENCE]["records"]
    if len(base) != 2 * len(samples):
        raise RuntimeError("Baseline timing incomplete")
    for name in names:
        item = report["variants"][name]
        if not item.get("error") and len(item["records"]) == len(base):
            item["timing"] = scored(base, item["records"])
            print(
                "Paired",
                name,
                round(item["timing"]["speedup"], 4),
                "eligible",
                item["fidelity"]["accepted"],
                flush=True,
            )
    report["candidate"] = select(report)
    report["benchmark_complete"] = True
    save()
    print("Panel complete. Candidate for full-stream validation:", report["candidate"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seconds", type=int, default=780)
    args = parser.parse_args()
    if file_sha(args.checkpoint) != args.expected or not args.report.name.endswith(".json"):
        raise ValueError("Verify benchmark inputs")
    if not (60 <= args.seconds <= 2220 and 0 <= args.workers <= 10):
        raise ValueError("Invalid time limit or worker count")
    from colab_segment import memory_gates

    info = cuda_info()
    require_gpu(os.getenv("SELECTPFN_GPU", "A100"), info)
    print(info, flush=True)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    gates = memory_gates(128, 6, info["memory_gb"])
    report = run_trials(state, torch.device("cuda"), gates, info, args.report, args.seconds, args.workers)
    if file_sha(args.checkpoint) != args.expected:
        raise RuntimeError("Source checkpoint changed during isolated benchmarking")
    report["verified_source_checkpoint"] = args.expected
    write_json(args.report, report)


if __name__ == "__main__":
    main()
