"""Assemble a verified, full-training report from nested main-0 evaluations.

The initial evaluation is never replaced. Incomplete extensions stay out of
the study until every planned replicate for that study is present. The
48,067-step preview exercises the same checks but cannot create a final study.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from scripts.budget_panel import eligible, put, selected
from scripts.check_studies import checksum, restore
from scripts.gp_colab_bridge import keep
from scripts.learning_curve import MODEL, check_header, verified_model
from selectpfn.bench import recover
from selectpfn.evaluate import COMMON

FINAL = 80000
ROOT = Path("runs/trajectory")
ORDER = (
    "main",
    "low",
    "known",
    "response",
    "sweep",
    "calibration",
    "support",
    "prediction",
    "support_predict",
)


def nested(first, whole, expected, larger):
    if list(first) != list(expected) or list(expected) != list(larger[: len(first)]):
        raise ValueError("A complete balanced panel must start each study")
    if list(whole) != list(larger[: len(whole)]) or any(whole.get(k) != v for k, v in first.items()):
        raise ValueError("The extension changed the balanced panel or skipped replicates")
    return whole if len(whole) == len(larger) else first


def paired(root, step, study, identity):
    base, extra = root / "results", root / "main-grid"
    first = eligible(study, "balanced", MODEL)
    full = eligible(study, "paper", MODEL)
    header, initial = selected(base, study, MODEL, first, strict=True)
    if not header:
        raise ValueError(f"Missing balanced data for {study}")
    check_header(header, step, study, identity)
    spec, expanded = selected(extra, study, MODEL, full, strict=True)
    if spec is not None and spec != header:
        raise ValueError(f"Model or evaluation settings differ for {study}")
    rows = initial if spec is None else expanded
    final = nested(initial, rows, first, full)
    for key, raw in rows.items():
        info = json.loads(raw)
        if (info["step"], info["method"], info["model"]) != (step, MODEL, identity["weights"][:16]):
            raise ValueError(f"Mismatched model at {study}/{key}")
    return (
        header,
        final,
        dict(balanced=len(first), available=len(rows), included=len(final), planned=len(full)),
    )


def selection(requested, through):
    """Run separate studies from the same verified weights in a fixed order."""
    if requested is None:
        requested = ORDER
    names = set(requested)
    if not names or len(names) != len(requested) or not names.issubset(ORDER):
        raise ValueError("Select distinct registered studies")
    if through is not None and (
        len(names) != 1
        or not names.issubset({"support_predict", "prediction"})
        or type(through) is not int
        or through not in (5, 10, 20, 30)
    ):
        raise ValueError("Replicate boundaries apply only to one prediction study")
    return tuple(s for s in ORDER if s in names)


def expand(root, study, identity, checkpoint, remaining, through=None):
    """Extend only a verified final checkpoint with the original inference settings."""
    if identity["step"] != FINAL or not math.isfinite(remaining) or remaining <= 0:
        raise ValueError("Require verified final weights and positive minutes")
    selection([study], through)
    dest = root / "main-grid"
    path = dest / study / f"{MODEL}.jsonl"
    if path.exists():
        recover(path)
    header, initial, counts = paired(root, FINAL, study, identity)
    target = counts["planned"] if through is None else through * (144 if study == "prediction" else 324)
    if counts["available"] >= target:
        return counts
    if not path.exists():
        put(dest, study, MODEL, header, initial)
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scripts.fast_eval",
            "--root",
            str(dest),
            "--checkpoint",
            str(checkpoint),
            "--study",
            study,
            "--panel",
            "paper",
            *([] if through is None else ["--reps", str(through)]),
            "--precision",
            "bf16",
            "--device",
            "mlx",
            "--packed",
            "--draws",
            "64",
            "--max-cells",
            "60000",
            "--minutes",
            str(remaining),
        ],
        check=True,
    )
    return paired(root, FINAL, study, identity)[2]


def collect(root, identity, destination=None):
    step = identity["step"]
    if destination is not None and step != FINAL:
        raise ValueError("Intermediate checkpoints cannot populate the final report")
    panels = {}
    for study in COMMON:
        meta, records, counts = paired(root, step, study, identity)
        if destination is not None:
            if study == "main" and counts["included"] != counts["planned"]:
                raise ValueError("Complete the 7,200 main cases first")
            put(destination, study, MODEL, meta, records)
        panels[study] = counts
    return panels


def freeze(root, identity, checkpoint):
    """Re-import the local study through the same validator as a Colab study."""
    if identity["step"] != FINAL:
        raise ValueError("Only the completed schedule can be frozen")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        panels = collect(root, identity, work / "paper/results")
        f = work / "study.zip"
        fields = ("config.json", "training.jsonl", f"model-{FINAL}.pt")
        with zipfile.ZipFile(f, "w") as z:
            for name in fields:
                entry = zipfile.ZipInfo(f"paper/checkpoints/{MODEL}/{name}")
                z.writestr(
                    entry, (checkpoint.parent / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED
                )
            for path in sorted((work / "paper/results").glob("*/*.json*")):
                entry = zipfile.ZipInfo(path.relative_to(work).as_posix())
                z.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        digest = checksum(f)
        label = f"studies-paper-{digest[:12]}"
        proof = restore(f, "paper", digest, work / "check")
        run = proof["runs"][MODEL]
        if not run["complete"] or run["states"][fields[-1]]["model"] != identity["weights"]:
            raise ValueError("Final model differs from the verified training state")
        expected = sum(v["included"] for v in panels.values())
        if proof["measurements"]["counters"]["records"] != expected:
            raise ValueError("Unexpected number of evaluation cases")
        restore(f, "paper", digest, Path("runs/colab") / label)
        keep(Path("output/colab") / f"{label}.zip", f.read_bytes())
        proof.update(panels=panels, source_checkpoint=identity["checkpoint_sha256"])
        keep(Path("output/verification") / f"{label}.json", (json.dumps(proof, indent=2) + "\n").encode())
    return label, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=(48067, FINAL), default=FINAL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extend", type=float, metavar="MINUTES")
    mode.add_argument("--freeze", action="store_true")
    parser.add_argument("--studies", choices=ORDER, nargs="+", help="Limit extension to selected studies")
    parser.add_argument("--through-reps", type=int, help="Stop a prediction extension at 5, 10, 20 or 30")
    args = parser.parse_args()
    if args.extend is None and (args.studies is not None or args.through_reps is not None):
        parser.error("Study selection applies only to --extend. A freeze always checks all studies.")
    try:
        studies = selection(args.studies, args.through_reps)
    except ValueError as exc:
        parser.error(str(exc))
    if args.step != FINAL and (args.freeze or args.extend is not None):
        parser.error("Only preview is available for the earlier checkpoint")
    if args.extend is not None and not (0 < args.extend <= 900):
        parser.error("Set between zero and 900 minutes, excluding zero")
    root = ROOT / f"step-{args.step}"
    checkpoint = Path(f"runs/colab/main-0-paper-{args.step}/paper/checkpoints/main-0/latest.pt")
    identity = verified_model(args.step)
    if args.step == FINAL:
        from scripts.a100_recovery import checked

        if checked(FINAL)[-1]["checkpoint"] != identity["checkpoint_sha256"]:
            raise ValueError("GPU validation and checkpoint disagree")
    if args.extend is not None:
        deadline = time.monotonic() + 60 * args.extend
        for study in studies:
            available = (deadline - time.monotonic()) / 60
            if available <= 0:
                break
            counts = expand(root, study, identity, checkpoint, available, args.through_reps)
            print(study, counts, flush=True)
            if counts["available"] < counts["planned"]:
                break
    elif args.freeze:
        label, counts = freeze(root, identity, checkpoint)
        print(json.dumps(counts, indent=2))
        print("Verified study for scripts.refresh --export", label)
    else:
        print(json.dumps(dict(step=args.step, preview=True, panels=collect(root, identity)), indent=2))


if __name__ == "__main__":
    main()
