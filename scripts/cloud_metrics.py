"""Summarize cumulative, append-only training evidence across verified CUDA snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import groupby
from pathlib import Path


def data(path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def dump(path, rows):
    if rows:
        with path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def study_exports(directory, work, single):
    """Include new milestones and verify identical logs and weights on repeated exports.

    Multi-model exports omit redundant Adam buffers once a model has finished.
    Compare the frozen weights for those models, even when the earlier single
    run also has a latest.pt containing a full optimizer.
    """
    existing = {tuple(x[:3]): x[3] for x in single}
    for path in sorted(directory.glob("studies-paper-*.json")):
        evidence = json.loads(path.read_text())
        profile = evidence["profile"]
        title = path.stem
        if profile != "paper" or title != f"studies-{profile}-{evidence['sha256'][:12]}":
            raise ValueError(f"Unidentified study export at {path}")
        for name, run in evidence["runs"].items():
            if not run["schedule_verified"] or run["name"] != name or run["profile"] != profile:
                raise ValueError(f"Unverified schedule in {path}")
            step = run["last"]["step"]
            state_name = f"model-{step}.pt" if run["complete"] else "latest.pt"
            state = run["states"][state_name]
            if not state["history"] or not all(h["device"].startswith("cuda") for h in state["history"]):
                continue
            prefix = Path(profile) / "checkpoints" / name
            folder = work / title / prefix
            for member in ("config.json", "training.jsonl", "performance.jsonl", state_name):
                key = str(prefix / member)
                if (
                    member == "performance.jsonl"
                    and not (folder / member).exists()
                    and key not in evidence["files"]
                ):
                    continue
                if sha(folder / member) != evidence["files"][key]:
                    raise ValueError(f"Changed file {title}/{key}")
            if state["sha256"] != evidence["files"][str(prefix / state_name)] or state["step"] != step:
                raise ValueError(f"Inconsistent state for {title}/{name}")
            key = profile, name, step
            if key in existing:
                prior = work / existing[key] / prefix
                for member in ("training.jsonl", state_name):
                    if sha(prior / member) != evidence["files"][str(prefix / member)]:
                        raise ValueError(f"Two exports disagree on {name} step {step}, {member}")
                continue
            existing[key] = title
            yield (
                *key,
                title,
                dict(
                    last=run["last"],
                    config=json.loads((folder / "config.json").read_text()),
                    history=state["history"],
                    checkpoint_sha256=state["sha256"],
                ),
            )


def live_backups(directory, work, profile, run, history):
    """Where the two records overlap, a live backup must be on the exported trajectory."""
    for path in sorted(directory.glob(f"backup-{run}-{profile}-*.json")):
        info = json.loads(path.read_text())
        key = path.stem.removeprefix("backup-")
        src = work / "live-backup" / key
        if not src.is_dir():
            continue
        for name, expected in info["manifest"]["sha256"].items():
            if name not in ("config.json", "latest.pt", "training.jsonl"):
                raise ValueError(f"Unexpected member {name}")
            with (src / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Backup member changed at {key}/{name}")
        extra = data(src / "training.jsonl")
        shared = min(len(extra), len(history))
        if (
            not shared
            or extra[:shared] != history[:shared]
            or extra[-1]["step"] != info["last_logged_step"]
        ):
            raise ValueError(f"Live backup has a different training history at {key}")
        yield dict(
            profile=profile,
            run=run,
            backup_step=info["step"],
            last_export=history[-1]["step"],
            shared_log_entries=shared,
            shared_through=history[shared - 1]["step"],
            fully_covered_by_export=history[-1]["step"] >= info["step"],
            checkpoint_sha256=info["checkpoint_sha256"],
        )


def collect(directory=Path("output/verification"), work=Path("runs/colab")):
    checks = []
    for f in directory.glob("colab-*.json"):
        q = json.loads(f.read_text())
        if not q.get("schedule_verified"):
            continue
        if not q["history"] or not any(h["device"].startswith("cuda") for h in q["history"]):
            continue
        if q["last"]["step"] < 1:
            raise ValueError(f)
        checks.append((q["profile"], q["name"], q["last"]["step"], f.stem.removeprefix("colab-"), q))
    checks.extend(study_exports(directory, work, tuple(checks)))
    all_log, segments, complete, live = [], [], [], []
    for (profile, run), group in groupby(sorted(checks), key=lambda x: x[:2]):
        prev = []
        for _, _, step, title, verify in group:
            source = work / title / profile / "checkpoints" / run
            log = data(source / "training.jsonl")
            perf = data(source / "performance.jsonl")
            if log[: len(prev)] != prev or verify["last"] != log[-1]:
                raise ValueError(f"Different training trajectory at {title}")
            n0 = prev[-1]["step"] if prev else 0
            phase = [u for u in perf if n0 < u["step"] <= step]
            elapsed = log[-1]["seconds"] - (prev[-1]["seconds"] if prev else 0)
            count = step - n0
            speed = elapsed / count
            if phase and sum(r["updates"] for r in phase) != count:
                raise ValueError(f"Partial performance coverage for {title}")
            devices = verify["history"]

            def avg(key):
                return sum(r[key] * r["updates"] for r in phase) / count if phase else ""

            row = dict(
                profile=profile,
                run=run,
                device=devices[-1]["hardware"],
                precision=devices[-1]["precision"],
                start=n0 + 1,
                step=step,
                steps_left=verify["config"]["steps"] - step,
                updates=count,
                segment_seconds=elapsed,
                seconds_per_update=speed,
                cumulative_tasks=log[-1]["tasks"],
                cumulative_cells=log[-1]["cells"],
                segment_compute_s=avg("compute_s"),
                segment_wait_s=avg("wait_s"),
                peak_allocated_gb=max((r["peak_gb"] for r in phase), default=""),
                checkpoint_sha256=verify["checkpoint_sha256"],
            )
            segments.append(row)
            prev = log
        complete.append(
            dict(
                profile=profile,
                run=run,
                planned=verify["config"]["steps"],
                step=step,
                tasks=prev[-1]["tasks"],
                cells=prev[-1]["cells"],
                training_seconds=prev[-1]["seconds"],
                complete=step == verify["config"]["steps"],
                checkpoint_sha256=verify["checkpoint_sha256"],
            )
        )
        all_log.extend(dict(profile=profile, run=run, **r) for r in prev)
        live.extend(live_backups(directory, work, profile, run, prev))
    dump(directory / "cuda_segments.csv", segments)
    dump(directory / "cuda_runs.csv", complete)
    dump(directory / "cuda_log.csv", all_log)
    dump(directory / "cuda_backups.csv", live)
    return segments


if __name__ == "__main__":
    for r in collect():
        print(
            f"{r['profile']} {r['run']} {r['start']}..{r['step']}: {r['seconds_per_update']:.3f}s/step,"
            f" {r['cumulative_tasks']:,} tasks, {r['cumulative_cells']:,} cells"
        )
