"""Offline rebundling and fresh-VM restoration of a tested GPU training session.

The original benchmark kit and two authenticated measurements stay immutable.
This tool only works from a verified export, not an interrupted console display.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "output"
PROBE = "SelectPFN-A100-paired-48067.json"
FINAL = "SelectPFN-A100-validation-48067.json"
KIT = "SelectPFN-A100-48067.zip"
REL = "paper/checkpoints/main-0/"
METER = "SelectPFN-A100-start.json"
START = 48067
ORIGINAL = "97b2054e502bf04ab4089d4d63e56e84fe74a8fe801171e45e898530ab149c2e"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_text())


def device(gpu):
    if "A100" in gpu["name"]:
        return "A100"  # Original immutable kit predates accelerator().
    if __package__:
        from scripts.a100_benchmark import accelerator
    else:
        from a100_benchmark import accelerator
    return accelerator(gpu["name"])


def filenames(target):
    return tuple(s.replace("A100", target) for s in (PROBE, FINAL))


def same_file(path, data):
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise FileExistsError(f"Refusing to replace {path}")
        return
    with path.open("xb") as out:
        out.write(data)


def verify_history(old, new, choice, gpu):
    from scripts.a100_benchmark import micro_limit

    if (
        not old["schedule_verified"]
        or not new["schedule_verified"]
        or old["checkpoint_sha256"] != ORIGINAL
        or old["last"]["step"] != START
        or new["config"] != old["config"]
        or new["history"][: len(old["history"])] != old["history"]
        or not START <= new["last"]["step"] <= 80000
    ):
        raise ValueError("Unverified training lineage")
    additional = new["history"][len(old["history"]) :]
    steps = [x["first_step"] for x in additional]
    if new["last"]["step"] == START:
        if steps or new["checkpoint_sha256"] != ORIGINAL:
            raise ValueError("Changed source checkpoint")
        return
    if not steps or steps[0] != START + 1 or steps != sorted(set(steps)) or steps[-1] > new["last"]["step"]:
        raise ValueError("Missing or repeated continuation")
    target = device(gpu) if "precision" in gpu else "A100"
    expected = dict(
        precision="fp16" if target == "T4" else "bf16",
        device="cuda",
        hardware=gpu["name"],
        library="torch " + gpu["torch"],
        micro_cells=micro_limit(choice["variant"], target),
        benchmark_option=choice["variant"],
        paired_source=ORIGINAL,
        loader_workers=choice["workers"],
        loader_prefetch=choice["prefetch"],
        benchmark_version=1,
    )
    for h in additional:
        if not all(h.get(k) == v for k, v in expected.items()):
            raise ValueError("Production settings differ from the GPU validation")


def verify_prefix(old_bytes, new_bytes, step):
    """Require byte-identical past logs and an unbroken stream of profiling windows."""
    with zipfile.ZipFile(io.BytesIO(old_bytes)) as old, zipfile.ZipFile(io.BytesIO(new_bytes)) as new:
        for name in ("training.jsonl", "performance.jsonl"):
            a, b = (x.read(REL + name) for x in (old, new))
            if not b.startswith(a) or not b.endswith(b"\n"):
                raise ValueError("Earlier measurements were changed")
            rows = [json.loads(row) for row in b[len(a) :].splitlines()]
            if name == "training.jsonl":
                observed = [row["step"] for row in rows]
            else:
                last = START
                for row in rows:
                    if row["updates"] < 1 or last + row["updates"] != row["step"]:
                        raise ValueError("Missing profile window")
                    last = row["step"]
                if last != step or [row["step"] for row in rows] != observed:
                    raise ValueError("Mismatched profile and training logs")


def checked(step, output=DEFAULT):
    from scripts import a100_audit, check_colab

    root, evidence = output / "colab", output / "verification"
    location = evidence / "a100"
    audit = read(location / "audit.json")
    target = device(audit["gpu"])
    kit = root / target.lower() / KIT.replace("A100", target)
    if target != "A100":
        generic = root / "gpu" / KIT.replace("A100", "GPU")
        if generic.is_file() and sha(generic.read_bytes()) == audit["kit_sha256"]:
            kit = generic
    probe, final = (location / name for name in filenames(target))
    if "flow" not in audit:
        raise ValueError("Complete the GPU stream comparison first")
    for path, digest in (
        (kit, audit["kit_sha256"]),
        (probe, audit["benchmark_sha256"]),
        (final, audit["flow"]["validation_sha256"]),
    ):
        a100_audit.match_sha(path, digest)
    live = a100_audit.proof(probe, kit, read(evidence / "a100-local-inputs.json"))
    live["flow"] = a100_audit.end_to_end(final, probe)
    if live != audit:
        raise ValueError("The saved analysis could not be reproduced")
    old = read(evidence / f"colab-main-0-paper-{START}.json")
    meta = read(evidence / f"colab-main-0-paper-{step}.json")
    segment = root / f"main-0-paper-{step}.zip"
    a100_audit.match_sha(segment, meta["archive_sha256"])
    source = root / f"main-0-paper-{START}.zip"
    a100_audit.match_sha(source, old["archive_sha256"])
    new = check_colab.verify(segment, "paper", "main-0")
    if any(new[k] != meta[k] for k in new) or step != new["last"]["step"]:
        raise ValueError("The local checkpoint evidence differs from the source")
    choice = audit["flow"]["selected"]
    verify_history(old, new, choice, audit["gpu"])
    verify_prefix(source.read_bytes(), segment.read_bytes(), step)
    return (
        kit,
        probe,
        final,
        segment,
        dict(
            step=step,
            checkpoint=new["checkpoint_sha256"],
            source=new["archive_sha256"],
            target=target,
            gpu=audit["gpu"],
            capacity=audit["flow"]["capacity"],
            selected=choice,
            paired=audit["benchmark_sha256"],
            validation=audit["flow"]["validation_sha256"],
        ),
    )


def limits(rate, allowance, target="A100"):
    floor = {"A100": 9.59, "G4": 1.32, "T4": 1.32, "L4": 2.73}.get(target, math.inf)
    if not (math.isfinite(rate) and floor <= rate <= 30 and 0 < allowance <= 76):
        raise ValueError("Confirm the live GPU rate and available budget for the new allocation")


def make(step, dest, output=DEFAULT):
    if not START <= step < 80000:
        raise ValueError("No optimization to resume at this step")
    kit, probe, final, segment, metadata = checked(step, output)
    with zipfile.ZipFile(kit) as z:
        files = {name: z.read(name) for name in z.namelist() if name.endswith(".py")}
    files.update(
        {
            probe.name: probe.read_bytes(),
            final.name: final.read_bytes(),
            "continuation.zip": segment.read_bytes(),
            "a100_recovery.py": Path(__file__).read_bytes(),
            "recovery.json": json.dumps(metadata, indent=2, sort_keys=True).encode(),
        }
    )
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry,
                data,
                compress_type=zipfile.ZIP_STORED if name.endswith(".zip") else zipfile.ZIP_DEFLATED,
            )
    digest = sha(packed.getvalue())
    dest.mkdir(exist_ok=True, parents=True)
    target = device(metadata["gpu"])
    stem = dest / f"SelectPFN-{target}-reprise-{step}.zip"
    same_file(stem, packed.getvalue())
    same_file(stem.with_suffix(".zip.sha256"), f"{digest}  {stem.name}\n".encode())
    code = launcher(stem.name, digest, step, target)
    same_file(stem.with_suffix(".py"), code.encode())
    print(stem, digest, stem.stat().st_size)
    return stem


def launcher(filename, digest, step, target="A100"):
    code = f'''#@title SelectPFN · reprise {target} validée · renseigner le tarif et le crédit restants
a100_mode = "idle" #@param {{type:"string"}}
a100_minutes = 0 #@param {{type:"integer"}}
a100_step = {step} #@param {{type:"integer"}}
a100_rate = {9.59 if target == "A100" else 0.0} #@param {{type:"number"}}
a100_allowance = 0.0 #@param {{type:"number"}}
if a100_mode != "idle":
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as a100_files
    a100_zip = Path("/content/{filename}")
    a100_sha = "{digest}"
    with a100_zip.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != a100_sha:
            raise ValueError("Empreinte différente")
    a100_dir = a100_zip.parent / ("a100-" + a100_sha[:14])
    a100_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(a100_zip) as packed:
        for member in packed.namelist():
            item = a100_dir / member
            if not item.resolve().is_relative_to(a100_dir.resolve()):
                raise ValueError(member)
            item.parent.mkdir(exist_ok=True, parents=True)
            if not item.exists():
                item.write_bytes(packed.read(member))
            if item.read_bytes() != packed.read(member):
                raise ValueError(member)
    runpy.run_path(str(a100_dir / "a100_recovery.py"))["dispatch"](
        a100_dir, a100_mode, a100_minutes, a100_step, a100_files.download, a100_rate, a100_allowance)
'''
    if target != "A100":
        code = code.replace("a100_", "gpu_").replace("gpu_recovery.py", "a100_recovery.py")
    compile(code, "recovery_cell.py", "exec")
    return code


def dispatch(root, action, minutes, step, send, rate, allowance):
    """In Colab only. Restoration never runs a training step."""
    import runpy

    cfg = root / "recovery.json"
    if not cfg.is_file():
        raise ValueError("Recovery metadata missing")
    # The extracted recovery module is loaded via run_path in the notebook,
    # so its sibling modules are not on sys.path until the subprocess starts.
    metadata = read(cfg)
    target = metadata.get("target", "A100")
    limits(rate, allowance, target)
    if action == "restore":
        if minutes or step != read(root / "recovery.json")["step"]:
            raise ValueError("Restore at the exported step and zero minutes")
        env = dict(
            os.environ,
            PYTHONPATH=str(root),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
        )
        subprocess.run(
            [
                sys.executable,
                str(root / "a100_recovery.py"),
                "restore",
                "--rate",
                str(rate),
                "--allowance",
                str(allowance),
            ],
            env=env,
            cwd=root,
            check=True,
            timeout=120,
        )
        return
    if action not in ("status", "export", "train"):
        raise ValueError("Available actions are restore, status, train and export")
    execute = runpy.run_path(str(root / "a100_session.py"))["execute"]
    args = (root, action, minutes, step, send, rate, allowance)
    if target == "A100":
        execute(*args)
    else:
        execute(*args, target)


def restore_vm(root, rate, allowance):
    from a100_benchmark import cuda_info
    from colab_segment import available_cpus
    from restore_host import restore

    cfg = read(root / "recovery.json")
    target = device(cfg["gpu"])
    if cfg.get("target", "A100") != target:
        raise ValueError("Recovery GPU mismatch")
    limits(rate, allowance, target)
    parent = root.parent
    meter = parent / METER.replace("A100", target)
    if meter.exists() or (parent / "SelectPFN-runs" / REL).exists():
        raise FileExistsError("This restoration requires a fresh session")
    start = time.monotonic()
    if cuda_info() != cfg["gpu"] or available_cpus() != cfg["capacity"]:
        raise RuntimeError("GPU, software, or CPU allocation differs from the validated VM")
    for name, key in zip(filenames(target), ("paired", "validation"), strict=True):
        data = (root / name).read_bytes()
        if sha(data) != cfg[key]:
            raise ValueError("Benchmark evidence mismatch")
        same_file(parent / name, data)
    result = restore(root / "continuation.zip", parent / "SelectPFN-runs", cfg["source"])
    if result["step"] != cfg["step"] or result["checkpoint"] != cfg["checkpoint"]:
        raise ValueError("Recovered point does not match local proof")
    same_file(meter, json.dumps(dict(start=start, rate=rate, allowance=allowance)).encode())
    print("Restored", result, "Tested settings", cfg["selected"], "Verify before starting training.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("build")
    prep.add_argument("step", type=int)
    prep.add_argument("--dest", type=Path, default=DEFAULT / "colab/a100/recovery")
    boot = sub.add_parser("restore")
    boot.add_argument("--rate", type=float, required=True)
    boot.add_argument("--allowance", type=float, required=True)
    opts = cli.parse_args()
    if opts.action == "build":
        make(opts.step, opts.dest)
    else:
        restore_vm(Path(__file__).resolve().parent, opts.rate, opts.allowance)
