"""Small, time-bounded interface for the private Colab notebook. No background tasks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

PAIR = "SelectPFN-A100-paired-48067.json"
FLOW = "SelectPFN-A100-validation-48067.json"
CHECKPOINT = "97b2054e502bf04ab4089d4d63e56e84fe74a8fe801171e45e898530ab149c2e"


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def execute(root, action, minutes, step, send, rate=9.59, allowance=76.0):
    """Debit all elapsed time after first use. Reconcile against the live panel as well."""
    if action not in ("bench", "flow", "train", "export", "status", "paired", "validation"):
        raise ValueError("Use bench, flow, train, export, status, paired or validation")
    if not 0 < allowance <= 76 or rate < 9.59:
        raise ValueError("Check the session limit and observed rate")
    import torch

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The requested A100 is required")
    work = root.parent / "SelectPFN-runs"
    outputs = root.parent
    folder = work / "paper/checkpoints/main-0"
    checkpoint = folder / "latest.pt"
    startfile = root.parent / "SelectPFN-A100-start.json"
    if not startfile.exists():
        if action != "bench":
            raise ValueError("Run bench first")
        startfile.write_text(json.dumps(dict(start=time.monotonic(), rate=rate, allowance=allowance)))
    meter = json.loads(startfile.read_text())
    elapsed = time.monotonic() - meter["start"]
    if elapsed < 0 or rate != meter["rate"] or allowance > meter["allowance"]:
        raise RuntimeError("Runtime identity or billing settings have changed")
    left = 3600 * allowance / rate - elapsed
    ceiling = dict(bench=900, flow=680, train=60 * minutes + 125).get(action, 0)
    if ceiling and ceiling + 180 > left:
        raise RuntimeError("Insufficient segment margin. Export and disconnect.")
    if action == "train" and (not 1 <= minutes <= 65 or not 48067 <= step < 80000):
        raise ValueError("Set the verified step and segment duration")
    print(
        "A100",
        torch.cuda.get_device_name(0),
        "mode",
        action,
        "segment allowance left",
        round(left * rate / 3600, 3),
        flush=True,
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        TORCHINDUCTOR_COMPILE_THREADS="1",
    )

    def invoke(script, *arguments, timeout=60, quiet=False):
        cmd = [sys.executable, "-u", str(root / script), *map(str, arguments)]
        log = outputs / ("SelectPFN-A100-" + action + ".log")
        proc = subprocess.Popen(
            cmd, env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        import selectors

        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        until = time.monotonic() + timeout
        try:
            with log.open("a", buffering=1) as f:
                while True:
                    if time.monotonic() >= until:
                        raise TimeoutError("A100 stage stopped at time limit")
                    if not sel.select(timeout=1.0) and proc.poll() is None:
                        continue
                    line = proc.stdout.readline()
                    if not line:
                        break
                    f.write(line)
                    if not quiet or line.startswith(
                        ("Validation summary", "End-to-end", "Discardable", "Rejecting", "Traceback")
                    ):
                        print(line, end="", flush=True)
                ret = proc.wait(timeout=10)
                if ret:
                    raise RuntimeError(f"Stage ended with code {ret}. " + log.read_text()[-1250:])
        finally:
            sel.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    common = ["--work", work, "--out", outputs]
    if action == "bench":
        if not checkpoint.is_file():
            invoke("a100_run.py", "restore", *common, timeout=75)
        if filehash(checkpoint) != CHECKPOINT:
            raise ValueError("Run the benchmark on a clean copy of update 48067")
        if not (outputs / FLOW).is_file():
            invoke(
                "a100_benchmark.py",
                "--checkpoint",
                checkpoint,
                "--expected",
                CHECKPOINT,
                "--report",
                outputs / PAIR,
                timeout=810,
            )
        artifact = outputs / PAIR
    elif action == "flow":
        if not (outputs / FLOW).is_file():
            invoke("a100_run.py", "flow", *common, timeout=670, quiet=True)
        artifact = outputs / FLOW
    elif action in ("train", "export"):
        invoke(
            "a100_run.py", action, *common, "--minutes", minutes, "--step", step, timeout=minutes * 60 + 120
        )
        done = torch.load(checkpoint, map_location="cpu", weights_only=True)["step"]
        artifact = outputs / f"SelectPFN-paper-main-0-{done}.zip"
    elif action == "status":
        print(json.loads((folder / "training.jsonl").read_bytes().splitlines()[-1]), flush=True)
        print("Checkpoint SHA256", filehash(checkpoint))
        return
    else:
        artifact = outputs / (PAIR if action == "paired" else FLOW)
    print("Download", artifact.name, artifact.stat().st_size, filehash(artifact), flush=True)
    send(str(artifact))
