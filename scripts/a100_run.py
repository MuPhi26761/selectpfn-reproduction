"""Colab production gate and disposable end-to-end comparison. All filenames are local."""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from selectpfn import train
from selectpfn.transfer import validate

if __package__:
    from . import a100_benchmark as bench
    from . import colab_segment
else:
    import a100_benchmark as bench
    import colab_segment

SOURCE = "97b2054e502bf04ab4089d4d63e56e84fe74a8fe801171e45e898530ab149c2e"
ARCHIVE = "dc2669a6be721216af723500e1999a83ef663fd9993111ef51fb705988a54393"
START = 48067
REL = Path("paper/checkpoints/main-0")
GPU = os.environ.get("SELECTPFN_GPU", "A100")
PROBE = f"SelectPFN-{GPU}-paired-48067.json"
FINAL = f"SelectPFN-{GPU}-validation-48067.json"
TRACE = f"SelectPFN-{GPU}-flow-48067.json"


def read(p):
    return json.loads(Path(p).read_text())


def verify_anchor(folder):
    if bench.file_sha(folder / "latest.pt") != SOURCE:
        raise ValueError("Expected the verified 48,067 step state")
    last = json.loads((folder / "training.jsonl").read_text().splitlines()[-1])
    if (last["step"], last["tasks"], last["cells"]) != (START, 7174052, 16823762160):
        raise ValueError("Incorrect source counters")
    if read(folder / "config.json") != train.config("main-0"):
        raise ValueError("Wrong schedule or architecture")


def archive(work, destination):
    folder = work / REL
    payload = (folder / "latest.pt").read_bytes()
    state = validate(payload, "paper", "main-0")
    current = int(state["step"])
    if current <= START or current > 80000:
        raise ValueError("No new training step to export")
    files = {"latest.pt": payload, "config.json": (folder / "config.json").read_bytes()}
    for f in ["training.jsonl", "performance.jsonl"]:
        lines = [
            line
            for line in (folder / f).read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n") and json.loads(line)["step"] <= current
        ]
        if json.loads(lines[-1])["step"] != current:
            raise ValueError("No matching final log")
        files[f] = b"".join(lines)
    if current == 80000:
        final = (folder / "model-80000.pt").read_bytes()
        import io

        model = torch.load(io.BytesIO(final), map_location="cpu", weights_only=True)
        if model["step"] != 80000 or not all(
            torch.equal(p, model["model"][k]) for k, p in state["model"].items()
        ):
            raise ValueError("The final weights differ from the optimizer checkpoint")
        files["model-80000.pt"] = final
        print("Final model SHA256", bench.file_sha(folder / "model-80000.pt"), flush=True)
    target = destination / f"SelectPFN-paper-main-0-{current}.zip"
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as z:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(str(REL / name))
            info.external_attr = 0o100644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    if target.exists() and bench.file_sha(tmp) != bench.file_sha(target):
        raise ValueError("Different export at same step")
    os.replace(tmp, target)
    print("Verified export", target.name, target.stat().st_size, bench.file_sha(target), flush=True)
    return target


def prefetched_batches(cfg, start, end, workers):
    """Queue up to eight batches per worker, always consume by the original step index."""
    if workers <= 0:
        for i in range(start, end):
            yield i, train.task_batch(i, cfg)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {}
        k = start
        try:
            for i in range(start, end):
                while k < min(i + 8 * workers, end):
                    futures[k] = pool.submit(train.task_batch, k, cfg)
                    k += 1
                yield i, futures.pop(i).result()
        finally:
            for future in futures.values():
                future.cancel()


@contextlib.contextmanager
def training_mode(variant, folder, info, workers, production, prefetch=2):
    gates = bench.activation_limits(variant, colab_segment.memory_gates(128, 6, info["memory_gb"]), GPU)
    orig = {
        k: getattr(train, k) for k in ("init_net", "record", "batches", "update_batch", "write_checkpoint")
    }
    try:
        train.init_net = lambda cfg: bench.configure(orig["init_net"](cfg), variant)
        if prefetch == 8:
            train.batches = prefetched_batches
        elif prefetch != 2:
            raise ValueError("Untested prefetch setting")
        colab_segment.attach_profile(train, folder, *gates, True)
        if production:

            def annotated(*a, **kw):
                a[7][-1].update(
                    benchmark_option=variant,
                    loader_workers=workers,
                    loader_prefetch=prefetch,
                    paired_source=SOURCE,
                    benchmark_version=1,
                )
                return orig["write_checkpoint"](*a, **kw)

            train.write_checkpoint = annotated
        with bench.attention(variant):
            yield gates
    finally:
        for k, f in orig.items():
            setattr(train, k, f)


def segment(folder, variant, workers, minutes, stop_at, production, info, prefetch=2):
    cfg = train.config("main-0")
    if read(folder / "config.json") != cfg:
        raise ValueError("Unexpected experiment")
    with training_mode(variant, folder, info, workers, production, prefetch) as gates:
        train.train(
            cfg,
            folder,
            device="cuda",
            precision=info["precision"],
            workers=workers,
            micro_cells=bench.micro_limit(variant, GPU),
            checkpoint_cells=gates[0],
            save_every=250,
            log_every=50 if production else 8,
            stop_after=stop_at,
            minutes=minutes,
        )


def trial(work, variant, workers, info, stop_at, prefetch):
    source = work / REL
    with tempfile.TemporaryDirectory(prefix="discard-", dir=work) as tmp:
        folder = Path(tmp) / "main-0"
        shutil.copytree(source, folder)
        bench.clean_cuda(torch.device("cuda"))
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        segment(folder, variant, workers, 6, stop_at, False, info, prefetch)
        seconds = time.monotonic() - begin
        log = [json.loads(x) for x in (folder / "training.jsonl").read_text().splitlines()]
        prof = [json.loads(x) for x in (folder / "performance.jsonl").read_text().splitlines()]
        if log[-1]["step"] != stop_at or prof[-1]["step"] != stop_at:
            raise RuntimeError("Validation did not reach its checkpoint")
        first = next(r for r in log if r["step"] == START + 13)
        end = log[-1]
        count = stop_at - first["step"]
        selected = [r for r in prof if r["step"] > first["step"]]
        assert sum(x["updates"] for x in selected) == count
        trial = dict(
            variant=variant,
            workers=workers,
            prefetch=prefetch,
            stop=stop_at,
            wall_s=seconds,
            measured_steps=count,
            steady_s=end["seconds"] - first["seconds"],
            speed=count * 3600 / (end["seconds"] - first["seconds"]),
            wait_s=sum(x["wait_s"] * x["updates"] for x in selected) / count,
            peak_gb=max(x["peak_gb"] for x in selected),
            log=[r for r in log if r["step"] > START],
        )
        result = validate((folder / "latest.pt").read_bytes(), "paper", "main-0")
        return trial, torch.cat([p.flatten() for p in result["model"].values()])


def choose_flow(trials):
    grouped = {}
    for r in trials:
        key = (r["variant"], r["workers"], r.get("prefetch", 2))
        grouped.setdefault(key, []).append(r)
    base = grouped[("auto", 5, 2)]
    if len(base) != 2:
        raise ValueError("Need two independent control trials")
    if not all(t["pass"] for t in base):
        raise ValueError("Control failed validation or exceeded the memory limit")
    accepted = []
    for key, results in grouped.items():
        if len(results) != len(base) or not all(v["pass"] for v in results):
            continue
        ratios = [b["steady_s"] / x["steady_s"] for b, x in zip(base, results, strict=True)]
        speedup = sum(b["steady_s"] for b in base) / sum(x["steady_s"] for x in results)
        if speedup >= 1.025 and min(ratios) > 1.0:
            accepted.append((speedup, key))
    best = max(accepted) if accepted else (1.0, ("auto", 5, 2))
    return dict(variant=best[1][0], workers=best[1][1], prefetch=best[1][2], speedup=best[0])


def flow(work, out, info):
    verify_anchor(work / REL)
    evidence = read(out / PROBE)
    if (
        evidence.get("verified_source_checkpoint") != SOURCE
        or not evidence.get("benchmark_complete")
        or evidence["gpu"]["name"] != info["name"]
        or evidence["candidate"] != bench.select(evidence)
    ):
        raise ValueError("Incomplete benchmark")
    choice = evidence["candidate"]
    # First 13 steps include the loader warmup. Then two matched windows of 48 and 64 steps.
    plans = [("auto", 5, 2)]
    if choice != "auto":
        plans.append((choice, 5, 2))
    extra_workers = min(8, max(3, colab_segment.available_cpus() - 1))
    if extra_workers == 5:
        extra_workers = 4
    plans.extend([(choice, extra_workers, 2), (choice, 5, 8), (choice, extra_workers, 8)])
    initial = torch.load(work / REL / "latest.pt", map_location="cpu", weights_only=True)
    weights0 = torch.cat([p.flatten() for p in initial["model"].values()])
    report = dict(
        source=SOURCE,
        benchmark_sha256=bench.file_sha(out / PROBE),
        gpu=info,
        tests=[],
        capacity=colab_segment.available_cpus(),
    )
    for run, stop in enumerate([START + 61, START + 77]):
        listing = plans if run == 0 else plans[::-1]
        trial_results = []
        for name, workers, prefetch in listing:
            print("Discardable validation", run + 1, name, workers, prefetch, flush=True)
            try:
                result, w = trial(work, name, workers, info, stop, prefetch)
                trial_results.append((result, w))
            except Exception as exc:
                if (name, workers, prefetch) == ("auto", 5, 2):
                    raise
                print("Rejecting trial", str(exc)[:300], flush=True)
        ref, wr = next(
            (r, w)
            for r, w in trial_results
            if (r["variant"], r["workers"], r["prefetch"]) == ("auto", 5, 2)
        )
        for r, w in trial_results:
            pairs = list(zip(r["log"], ref["log"], strict=True))
            if not all(a[k] == b[k] for a, b in pairs for k in ("step", "cells", "tasks", "lr")):
                raise ValueError("Inconsistent optimizer stream")
            r["max_loss_diff"] = {
                k: max(abs(a[k] - b[k]) for a, b in pairs) for k in ("selection_bce", "prediction_nll")
            }
            r["delta_ratio"] = float((w - wr).norm() / ((wr - weights0).norm().clamp(min=1e-12)))
            r["pass"] = bool(
                r["max_loss_diff"]["selection_bce"] <= 0.002
                and r["max_loss_diff"]["prediction_nll"] <= 0.01
                and r["delta_ratio"] <= 0.08
                and r["peak_gb"] < info["memory_gb"] * 0.9
            )
            print(
                "Validation summary",
                run + 1,
                r["variant"],
                r["workers"],
                r["prefetch"],
                round(r["speed"]),
                r["pass"],
                round(r["delta_ratio"], 6),
                flush=True,
            )
            report["tests"].append(r)
        bench.write_json(out / TRACE, report)
    verify_anchor(work / REL)
    report["selected"] = choose_flow(report["tests"])
    report["anchor_verified"] = True
    bench.write_json(out / FINAL, report)
    print("End-to-end selected", report["selected"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["restore", "flow", "train", "export"])
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--minutes", type=int, default=0)
    p.add_argument("--step", type=int)
    a = p.parse_args()
    folder = a.work / REL
    if a.mode == "restore":
        from restore_host import restore

        print(restore(Path(__file__).parent / "segment.zip", a.work, ARCHIVE))
        verify_anchor(folder)
        return
    if a.mode == "export":
        archive(a.work, a.out)
        return
    info = bench.cuda_info()
    bench.require_gpu(GPU, info)
    if a.mode == "flow":
        flow(a.work, a.out, info)
        return
    if not (1 <= a.minutes <= 65):
        raise ValueError("One bounded segment at a time")
    latest = validate((folder / "latest.pt").read_bytes(), "paper", "main-0")
    if latest["step"] != a.step or a.step is None or not START <= a.step < 80000:
        raise ValueError("Confirm the current checkpoint before running the next segment")
    if a.step == START:
        verify_anchor(folder)
    evidence = read(a.out / PROBE)
    proof = read(a.out / FINAL)
    if (
        not proof.get("anchor_verified")
        or proof["source"] != SOURCE
        or proof["gpu"]["name"] != info["name"]
        or proof["benchmark_sha256"] != bench.file_sha(a.out / PROBE)
        or proof["selected"] != choose_flow(proof["tests"])
        or evidence["verified_source_checkpoint"] != SOURCE
        or evidence["candidate"] != bench.select(evidence)
        or proof["selected"]["variant"] not in {"auto", evidence["candidate"]}
    ):
        raise RuntimeError("Benchmark evidence mismatch")
    option = proof["selected"]
    print("Production", option, "target 80000", "time limit", a.minutes, flush=True)
    segment(folder, option["variant"], option["workers"], a.minutes, 80000, True, info, option["prefetch"])
    archive(a.work, a.out)


if __name__ == "__main__":
    main()
