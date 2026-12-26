"""Verify Colab GP exports against the archived 4,738-step state without fitting a model.

Each --segment takes the downloaded file and the SHA-256 displayed by Colab.
Use chronological order, including the export at the end of the first phase.
The destination is separate from the live experiment and may be reused only
when its files are unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path

from scripts.check_studies import checksum, restore
from scripts.gp_colab_bridge import CELLS, FIRST, REL, ROOT, TASKS, gpu_family, keep

KIT = ROOT / "output/colab/compact/SelectPFN-GP-compact-4738.zip"
SOURCE = "f6cea8ff9562a636ddc5579b2acf36470b6b2a018c6dcc0d66c592f919206054"
LOG = REL + "training.jsonl"
INITIAL = 4738
BOUNDARY = 25000
END = 100000


def check_snapshot(data):
    if data["profile"] != "compact" or set(data["runs"]) != {"gp"}:
        raise ValueError("Only the compact GP experiment belongs in this series")
    run = data["runs"]["gp"]
    step = run["last"]["step"]
    if not run["schedule_verified"] or run["steps"] != END or not INITIAL <= step <= END:
        raise ValueError("Unexpected GP schedule")
    names = {"config.json", "training.jsonl", "latest.pt"}
    names.update(f"model-{n}.pt" for n in (BOUNDARY, END) if step >= n)
    if set(data["files"]) != {REL + name for name in names}:
        raise ValueError("Expected a training snapshot and all reached GP milestones")
    last = run["states"]["latest.pt"]
    if (
        last["step"] != step
        or not last["optimizer_verified"]
        or last["train_seconds"] != run["last"]["seconds"]
        or not math.isfinite(last["train_seconds"])
    ):
        raise ValueError("The optimizer and training log must end at the same update")
    return run


def check_change(previous, current, old_log, new_log):
    """Check ancestry and both GP milestones after verifying tensors and training schedules."""
    old, new = map(check_snapshot, (previous, current))
    start, stop = old["last"]["step"], new["last"]["step"]
    limit = BOUNDARY if start < BOUNDARY else END
    if not start < stop <= limit:
        raise ValueError("Require increasing updates and a separate export at step 25,000")
    if not old_log.endswith(b"\n") or not new_log.startswith(old_log) or not new_log.endswith(b"\n"):
        raise ValueError("The original training log has changed")
    for name, sha in previous["files"].items():
        if name not in (LOG, REL + "latest.pt") and current["files"].get(name) != sha:
            raise ValueError("The GP configuration or a completed milestone has changed")
    before = old["states"]["latest.pt"]["history"]
    after = new["states"]["latest.pt"]["history"]
    if len(after) != len(before) + 1 or after[:-1] != before:
        raise ValueError("Expected one uninterrupted Colab segment per export")
    extra = after[-1]
    gpu = gpu_family(extra["hardware"])
    expected = dict(
        device="cuda", precision="fp16" if gpu == "T4" else "bf16", first_step=start + 1, micro_cells=30000
    )
    if any(extra.get(k) != v for k, v in expected.items()):
        raise ValueError("Different GPU, precision, starting step or microbatch")
    suffix = [json.loads(line)["step"] for line in new_log[len(old_log) :].splitlines()]
    steps = {start + 1, stop, *range(100 * (start // 100 + 1), stop, 100)}
    if suffix != sorted(steps):
        raise ValueError("Missing or unexpected Colab training log entries")
    duration = new["last"]["seconds"] - old["last"]["seconds"]
    if not duration > 0:
        raise ValueError("Non-increasing training clock")
    return dict(
        source=previous["sha256"],
        archive=current["sha256"],
        first_step=start + 1,
        last_step=stop,
        tasks=new["last"]["tasks"] - old["last"]["tasks"],
        cells=new["last"]["cells"] - old["last"]["cells"],
        seconds=duration,
        updates_per_hour=3600 * (stop - start) / duration,
        hardware=extra["hardware"],
        precision=extra["precision"],
        checkpoint=new["states"]["latest.pt"]["sha256"],
    )


def verify(segments, destination=None, kit=KIT):
    if checksum(kit) != SOURCE:
        raise ValueError("Verify the initial GP kit")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.zip"
        with zipfile.ZipFile(kit) as z:
            base.write_bytes(z.read("base.zip"))
        folder = Path(tmp) / "initial"
        previous = restore(base, "compact", FIRST, folder)
        initial = check_snapshot(previous)["last"]
        if (initial["step"], initial["tasks"], initial["cells"]) != (INITIAL, TASKS, CELLS):
            raise ValueError("Unexpected starting counters")
        ledger = []
        for i, (archive, sha) in enumerate(segments):
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("Enter the exact SHA-256 printed at export")
            new = Path(tmp) / str(i)
            current = restore(Path(archive), "compact", sha, new)
            ledger.append(
                check_change(previous, current, (folder / LOG).read_bytes(), (new / LOG).read_bytes())
            )
            previous, folder = current, new
        run = previous["runs"]["gp"]
        summary = dict(
            anchor=FIRST,
            segments=ledger,
            last=run["last"],
            complete=run["complete"],
            milestones={k: v["sha256"] for k, v in run["states"].items() if k.startswith("model-")},
        )
        if destination is not None:
            if not ledger:
                raise ValueError("No new export to install")
            # Recheck the last archive on installation, including its externally recorded digest.
            root = Path(destination) / f"compact-gp-{run['last']['step']}"
            restored = restore(Path(segments[-1][0]), "compact", previous["sha256"], root / "run")
            if restored != previous:
                raise ValueError("Installation differs from the verified snapshot")
            keep(root / "lineage.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
            keep(root / "export.zip", Path(segments[-1][0]).read_bytes())
            if checksum(root / "export.zip") != previous["sha256"]:
                raise ValueError("Saved archive differs")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", nargs=2, action="append", default=[], metavar=("ARCHIVE", "SHA256"))
    parser.add_argument("--destination", type=Path, help="Optional parent for a verified copy")
    args = parser.parse_args()
    print(json.dumps(verify(args.segment, args.destination), indent=2, allow_nan=False))
