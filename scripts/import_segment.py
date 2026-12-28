"""Bring a trusted notebook training export back to local disk, keeping snapshots immutable."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from check_colab import verify

from selectpfn.transfer import pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--profile", choices=["short", "compact", "paper"], default="paper")
    parser.add_argument("--run", default="main-0")
    parser.add_argument("--sha256")
    parser.add_argument("--bundle", action="store_true")
    args = parser.parse_args()
    profile = args.profile
    name = args.run
    with args.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if args.sha256 and args.sha256.lower().strip() != digest:
        raise ValueError("Wrong download hash")
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValueError("Invalid run")
    with zipfile.ZipFile(args.archive) as z:
        info = z.getinfo(f"{profile}/checkpoints/{name}/training.jsonl")
        if info.file_size > 50 * 1024**2:
            raise ValueError("Unexpected log size")
        step = int(json.loads(z.read(info).splitlines()[-1])["step"])
    title = f"{name}-{profile}-{step}"
    work = Path("runs/colab") / title
    checked = verify(args.archive, profile, name, work=work)
    source = work / profile / "checkpoints" / name
    archive = Path("output/colab") / f"{title}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        shutil.copyfile(args.archive, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Existing export has different contents. Retain both.")
    with zipfile.ZipFile(archive) as z:
        for i in z.infolist():
            if not (
                i.filename.startswith((f"{profile}/results/", "cloud-controls/results/"))
                or i.filename
                in (f"{profile}/checkpoints/{name}/performance.jsonl", f"{profile}/report/runtime.log")
            ):
                continue
            data = z.read(i)
            dest = work / i.filename
            if dest.suffix not in (".json", ".jsonl", ".log"):
                raise ValueError("Unexpected experiment record")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError("Conflicting prior export")
            if not dest.exists():
                dest.write_bytes(data)
    for domain, key in ((profile, "records"), ("cloud-controls", "cpu_controls")):
        other = work / domain / "results"
        if other.exists() and any(other.glob("*/*.jsonl")):
            from check_runs import audit

            checked[key] = audit(other)
            print("Additional measurements", domain, checked[key]["counters"])
    if args.bundle:
        bundle = Path("output/checkpoints") / f"{title}.zip"
        manifest = pack(source, bundle, profile, name)
        checked["bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        assert manifest["step"] == step
    log = Path("output/verification") / f"colab-{title}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(checked, indent=2) + "\n")
    print("Archive", archive, digest)
    print("Checkpoint", source / "latest.pt", checked["checkpoint_sha256"])
    if args.bundle:
        print("Recovery bundle", bundle, checked["bundle_sha256"])
    print("Measured", checked["last"])


if __name__ == "__main__":
    main()
