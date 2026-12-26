"""Verify a locally rehearsed Colab CLI transfer and every previously saved record."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from scripts.check_studies import restore
from scripts.cli_colab import checksum


def verify(export, sha256):
    base = export.parent
    settings = json.loads((base / "manifest.json").read_text())
    profile = settings["settings"]["profile"]
    source = base / settings["input"]
    if checksum(source) != settings["sha256"] or checksum(export) != sha256:
        raise ValueError("An archive has changed")
    if not all(checksum(base / f) == h for f, h in settings["programs"].items()):
        raise ValueError("The generated programs have changed")
    original = {}
    entries = {}
    with zipfile.ZipFile(source) as z:
        for name in z.namelist():
            target = name
            if settings["format"] == "training":
                if name.startswith(f"{profile}/results/"):
                    target = "cloud-controls/" + name.split("/", 1)[1]
                if name == f"{profile}/report/runtime.log":
                    continue
            if target in entries:
                raise ValueError("Duplicate target")
            raw = z.read(name)
            original[target] = hashlib.sha256(raw).hexdigest()
            entries[target] = raw.count(b"\n") if target.endswith(".jsonl") else 0
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        report = restore(export, profile, sha256, Path(tmp) / "restored")
    failed = [f for f, h in original.items() if report["files"].get(f) != h]
    if failed:
        raise ValueError(f"Different original files {failed}")
    if settings["settings"]["dry_run"] and set(report["files"]) != set(original):
        raise ValueError("The preview unexpectedly generated new results")
    return dict(
        environment="Local CPU. No Google account or remote runtime used for this transfer test.",
        preparation=settings,
        export_sha256=sha256,
        files_recovered_identically=len(original),
        files_added=len(report["files"]) - len(original),
        original_control_records=sum(n for k, n in entries.items() if k.startswith("cloud-controls/")),
        controls=report["cpu_controls"]["counters"],
        evaluations=report["measurements"]["counters"],
        runs=report["runs"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    proof = verify(a.export, a.sha256)
    a.out.write_text(json.dumps(proof, indent=2) + "\n")
    print(a.out, "files recovered", proof["files_recovered_identically"], "added", proof["files_added"])
