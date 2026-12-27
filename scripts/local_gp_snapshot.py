"""Save a verifiable training export from a local continuation of the compact GP run.

Only pass prior *stopped* segments to --prior. A snapshot made while the same
trainer continues is a recovery point, not another segment of its history.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path

from scripts.bundle_models import capture
from scripts.gp_colab_bridge import REL, digest, keep
from scripts.gp_series import BOUNDARY, END, GPU_KIT, verify


def make_archive(work):
    files = capture(work, "compact", "gp")
    # Training-only GP exports retain AdamW at the final milestone as well.
    if "latest.pt" not in files:
        files["latest.pt"] = (work / REL / "latest.pt").read_bytes()
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as archive:
        for name, value in sorted(files.items()):
            entry = zipfile.ZipInfo(REL + name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
    return result.getvalue()


def save(work, directory, prior=(), *, required_step=None, evaluation=None):
    prior = tuple(prior)
    data = make_archive(work)
    sha = digest(data)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gp.zip"
        path.write_bytes(data)
        segments = [*prior, (path, sha)]
        report = verify([], kit=GPU_KIT, local_segments=segments)
        step = report["last"]["step"]
        if required_step is not None and step != required_step:
            raise ValueError(f"Snapshot at {step}, requested {required_step}")
        if evaluation is not None and step not in (BOUNDARY, END):
            raise ValueError("Only install evaluation weights at the two GP milestones")
        out = directory / f"SelectPFN-compact-gp-{step}.zip"
        keep(out, data)
        keep(out.with_suffix(".zip.sha256"), f"{sha}  {out.name}\n".encode())
        keep(out.with_suffix(".json"), (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        if evaluation is not None:
            verify([], kit=GPU_KIT, local_segments=[*prior, (out, sha)], evaluation=evaluation)
    return out, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/compact-local"))
    parser.add_argument("--directory", type=Path, default=Path("output/checkpoints/compact-local"))
    parser.add_argument("--prior", nargs=2, action="append", default=[], metavar=("ARCHIVE", "SHA256"))
    parser.add_argument("--step", type=int)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    path, report = save(
        args.work, args.directory, args.prior, required_step=args.step, evaluation=args.evaluation
    )
    print(path, report["segments"][-1])
