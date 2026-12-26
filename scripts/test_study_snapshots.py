"""Verify that multi-model and single-model exports identify the same Colab run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from scripts.check_studies import restore
from scripts.cloud_metrics import collect, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    args = parser.parse_args()
    title = f"main-0-paper-{args.step}"
    source = Path("runs/colab") / title / "paper/checkpoints/main-0"
    evidence = Path("output/verification")
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        base = Path(tmp)
        proof = base / "proof"
        work = base / "runs"
        proof.mkdir()
        target = work / title / "paper/checkpoints/main-0"
        shutil.copytree(source, target)
        single = "colab-" + title + ".json"
        shutil.copyfile(evidence / single, proof / single)
        # The first allocation preceded performance telemetry. Include the
        # earlier boundaries so no record appears to cover an unmeasured gap.
        for path in evidence.glob("colab-main-0-paper-*.json"):
            if int(path.stem.split("-")[-1]) >= args.step:
                continue
            previous = path.stem.removeprefix("colab-")
            directory = Path(previous) / "paper/checkpoints/main-0"
            (work / directory).mkdir(parents=True)
            for f in (Path("runs/colab") / directory).glob("*.jsonl"):
                shutil.copyfile(f, work / directory / f.name)
            shutil.copyfile(path, proof / path.name)
        expected = collect(proof, work)
        assert expected[-1]["step"] == args.step
        original = sha(proof / "cuda_log.csv")
        cfg = json.loads((source / "config.json").read_text())
        archive = base / "snapshot.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for file in sorted(source.iterdir()):
                if file.suffix not in (".json", ".jsonl", ".pt"):
                    continue
                if args.step == cfg["steps"] and file.name == "latest.pt":
                    continue
                z.write(file, "paper/checkpoints/main-0/" + file.name)
        digest = sha(archive)
        name = "studies-paper-" + digest[:12]
        result = restore(archive, "paper", digest, work / name)
        summary = proof / (name + ".json")
        summary.write_text(json.dumps(result))
        assert collect(proof, work) == expected
        assert sha(proof / "cuda_log.csv") == original
        (proof / single).unlink()
        alt = collect(proof, work)
        assert len(alt) == len(expected) and alt[-1]["step"] == args.step
        assert sha(proof / "cuda_log.csv") == original
        shutil.copyfile(evidence / single, proof / single)
        path = work / name / "paper/checkpoints/main-0/training.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        try:
            collect(proof, work)
        except ValueError as exc:
            assert "Changed file" in str(exc)
        else:
            raise AssertionError("A changed trajectory was accepted")
        result["files"]["paper/checkpoints/main-0/training.jsonl"] = sha(path)
        summary.write_text(json.dumps(result))
        try:
            collect(proof, work)
        except ValueError as exc:
            assert "Two exports disagree" in str(exc)
        else:
            raise AssertionError("A conflicting trajectory was accepted")
        evidence_file = dict(
            step=args.step,
            checkpoint=expected[-1]["checkpoint_sha256"],
            study=alt[-1]["checkpoint_sha256"],
            csv=original,
            byte_identical=True,
            duplicate_counted_once=True,
            changed_file_rejected=True,
            inconsistent_exports_rejected=True,
            model_only=args.step == cfg["steps"],
            config_sha=hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
        )
        (evidence / f"check_study_export_{args.step}.json").write_text(
            json.dumps(evidence_file, indent=2) + "\n"
        )
        print(args.step, "updates verified, both negative controls rejected.")


if __name__ == "__main__":
    main()
