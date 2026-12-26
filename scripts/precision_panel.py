"""Evaluate the same fixed weights twice. No published entries are read or modified."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.tie_sensitivity import tie_effect
from selectpfn.bench import parts, recover
from selectpfn.data import dataset, grid
from selectpfn.evaluate import source_info
from selectpfn.inference import Predictor
from selectpfn.power import paused
from selectpfn.report import write_csv
from selectpfn.scoring import score
from selectpfn.statistics import bootstrap

METRICS = ("auprc", "auroc", "tpr", "fdp", "exact", "selected", "tied", "random_order", "brier")


def measure(net, d):
    q = np.asarray(net.probabilities(d.X, d.y), np.float64)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Invalid inclusion probabilities")
    by_ties = tie_effect(q, d.active)
    row = score(d, q, q > 0.5)
    if abs(row["auprc"] - by_ties["ap"]) > 1e-12:
        raise ValueError("Inconsistent non-interpolated average precision")
    row.update(
        tied=by_ties["tied"] / len(q),
        random_order=by_ties["random_order"],
        brier=float(np.square(q - d.truth).mean()),
    )
    return dict(q=q.tolist(), **{k: row[k] for k in METRICS})


def summarize(rows, tag):
    out = []
    for study in ("low", "main"):
        panel = [v for v in rows if v["study"] == study]
        for p in [None] + sorted({r["p"] for r in panel}):
            cases = [v for v in panel if p is None or v["p"] == p]
            if not cases:
                continue
            all_x = np.concatenate([v["fp32"]["q"] for v in cases])
            all_y = np.concatenate([v["bf16"]["q"] for v in cases])
            decisions = int(np.count_nonzero((all_x > 0.5) != (all_y > 0.5)))
            changed = sum(v["changed"] > 0 for v in cases)
            for k in METRICS:
                x, y = (np.array([v[precision][k] for v in cases]) for precision in ("fp32", "bf16"))
                b = bootstrap(y - x, ("precision", tag, study, p, k))
                out.append(
                    dict(
                        study=study,
                        p=p or "all",
                        datasets=len(x),
                        metric=k,
                        fp32=float(x.mean()),
                        bf16=float(y.mean()),
                        difference=b["estimate"],
                        lo=b.get("lo"),
                        hi=b.get("hi"),
                        pairs=len(all_x),
                        changed=decisions,
                        changed_datasets=changed,
                        max_abs_pip=float(np.abs(all_x - all_y).max()),
                        mean_abs_pip=float(np.abs(all_x - all_y).mean()),
                    )
                )
    return out


def evaluate(checkpoint, out, device, reps):
    nets = {prec: Predictor(checkpoint, device=device, precision=prec) for prec in ("fp32", "bf16")}
    specs = {prec: source_info(net)[1] for prec, net in nets.items()}
    fp = specs["fp32"]
    if specs["bf16"]["sha256"] != fp["sha256"] or fp["config"]["name"] not in (
        "main-0",
        "large",
        "ablation",
    ):
        raise ValueError("Use the same selection checkpoint")
    tag = f"{fp['method']}-{fp['step']}-{device}"
    dest = out / tag
    dest.mkdir(exist_ok=True, parents=True)
    spec = dest / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != specs:
        raise ValueError("Checkpoint or device changed")
    spec.write_text(json.dumps(specs, indent=2) + "\n")
    file = dest / "rows.jsonl"
    recover(file)
    rows = list(parts(file))
    done = {v["key"] for v in rows}
    jobs = [(s, c) for s in ("low", "main") for c in grid(s, reps) if c.key not in done]
    start = time.monotonic()
    with file.open("a", buffering=1) as f:
        for i, (study, case) in enumerate(jobs, 1):
            if paused(out) or paused(dest):
                raise SystemExit(75)
            d = dataset(case, m=0)
            obs = {prec: measure(net, d) for prec, net in nets.items()}
            x, y = (np.asarray(obs[prec]["q"]) for prec in nets)
            v = dict(
                study=study,
                key=case.key,
                p=case.p,
                n=case.n,
                fingerprint=d.fingerprint(),
                active=d.active.tolist(),
                changed=int(np.count_nonzero((x > 0.5) != (y > 0.5))),
                **obs,
            )
            print(json.dumps(v, allow_nan=False, separators=(",", ":")), file=f)
            rows.append(v)
            if i == 1 or i % 16 == 0 or i == len(jobs):
                t = time.monotonic() - start
                print(
                    f"{tag} {i}/{len(jobs)} in {t:.1f}s, ETA {(len(jobs) - i) * t / i / 60:.1f}min",
                    flush=True,
                )
    if len(rows) != 192 * reps or len(set(v["key"] for v in rows)) != len(rows):
        raise ValueError("Unexpected panel size or duplicate row")
    summary = summarize(rows, tag)
    write_csv(dest / "summary.csv", summary)
    for r in summary:
        if r["metric"] == "auprc" and r["p"] == "all":
            print(r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("output/verification/precision"))
    p.add_argument("--device", choices=("mlx", "cpu", "cuda"), default="mlx")
    p.add_argument("--reps", type=int, default=1)
    evaluate(**vars(p.parse_args()))
