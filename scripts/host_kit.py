"""Package one verified training segment and the helper scripts for a new Colab VM."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HELPERS = ("colab_segment", "restore_host", "check_colab", "run_studies", "fast_eval")


def file_digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def make_kit(path, expected, out):
    if file_digest(path) != expected:
        raise ValueError(f"{path} does not match the verified export.")
    files = {"segment.zip": path}
    for helper in HELPERS:
        file = Path(__file__).with_name(f"{helper}.py")
        # Recovery kits are for the originally submitted notebook, whose
        # continuation cell checks the exact digest of its runtime helpers.
        if helper == "run_studies":
            file = Path(__file__).resolve().parents[1] / "output" / "colab" / file.name
            if file_digest(file) != "824c561efb228cb1aabd41e08e44edafcac38d1b1433028c610544a61fd8f6ba":
                raise ValueError("Unrecognized study runner in the legacy recovery kit")
        files[file.name] = file
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as archive:
        for name, file in sorted(files.items()):
            item = zipfile.ZipInfo(name)
            item.external_attr = 0o100644 << 16
            archive.writestr(item, file.read_bytes())
    digest = file_digest(tmp)
    if out.exists() and file_digest(out) != digest:
        raise FileExistsError(f"Different kit already present at {out}")
    tmp.replace(out)
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n")
    print(out, digest, out.stat().st_size)
    print("Segment", expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=int)
    p.add_argument("--profile", default="paper", choices=["paper", "compact", "short"])
    p.add_argument("--name", default="main-0")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    title = f"{args.name}-{args.profile}-{args.step}"
    source = Path("output/colab") / (title + ".zip")
    meta = json.loads((Path("output/verification") / f"colab-{title}.json").read_text())
    if not meta["schedule_verified"] or meta["last"]["step"] != args.step:
        raise ValueError("A verified full training export is required")
    make_kit(source, meta["archive_sha256"], args.out or source.with_name("recover-" + title + ".zip"))
