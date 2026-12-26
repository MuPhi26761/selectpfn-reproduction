"""Replay a fixed prefix of GP task selections in CPU FP32 for an archived run."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from selectpfn.bench import parts
from selectpfn.evaluate import source_info
from selectpfn.inference import Predictor
from selectpfn.prior import Prior, task_at
from selectpfn.report import dump, write_csv


def summarize(v, xs):
    z = np.concatenate(xs)
    valid = [item for item in v if item["ap"] is not None]
    return dict(
        tasks=len(xs),
        total_pips=len(z),
        identical_within_task=int(sum(np.ptp(x) == 0 for x in xs)),
        median_range=float(np.median([np.ptp(x) for x in xs])),
        max_range=max(float(np.ptp(x)) for x in xs),
        min_pip=float(z.min()),
        max_pip=float(z.max()),
        selected=int((z > 0.5).sum()),
        mean_mae=float(np.mean([item["mae"] for item in v])),
        valid_ap_tasks=len(valid),
        mean_ap=float(np.mean([item["ap"] for item in valid])) if valid else None,
    )


def check(checkpoint, folder, count, out):
    net = Predictor(checkpoint, device="cpu", precision="fp32")
    name, src = source_info(net)
    meta = json.loads((folder / f"{name}.meta.json").read_text())
    if meta["sha256"] != src["sha256"] or meta["step"] != src["step"]:
        raise ValueError("Not the recorded parameters")
    ref = {r["key"]: r for r in parts(Path("results/numerics/gp.jsonl")) if int(r["key"]) < count}
    rows = {r["key"]: r for r in parts(folder / f"{name}.jsonl") if int(r["key"]) < count}
    all_data = []
    xs = {"saved": [], "replay": []}
    values = {"saved": [], "replay": []}
    for i in range(count):
        r = rows[str(i)]
        gp = ref[str(i)]
        t = task_at(i, prior=Prior("gp"), study="exact")
        assert r["n"] == gp["n"] == t.n and r["p"] == gp["p"] == len(t.mask)
        assert r["active"] == gp["active"] == np.flatnonzero(t.mask).tolist()
        assert r["model"] == meta["sha256"][:16] and r["step"] == meta["step"]
        pi = np.asarray(gp["pip"])
        re = net.probabilities(t.x[: t.n], t.info["y_raw"][: t.n]).astype(float)
        saved = np.asarray(r["pip"])
        diff = np.abs(saved - re)
        stats = dict(
            i=i,
            n=t.n,
            p=r["p"],
            active=int(t.mask.sum()),
            mean_abs=float(diff.mean()),
            max_abs=float(diff.max()),
            same_decisions=bool(np.array_equal(saved > 0.5, re > 0.5)),
        )
        for k, a in [("saved", saved), ("replay", re)]:
            xs[k].append(a)
            m = dict(
                pip_range=float(np.ptp(a)),
                mae=float(np.mean(abs(a - pi))),
                ap=float(average_precision_score(t.mask, a)) if 0 < t.mask.sum() < len(t.mask) else None,
            )
            values[k].append(m)
            stats.update({f"{k}_{j}": val for j, val in m.items()})
        all_data.append(stats)
    err = abs(np.concatenate(xs["saved"]) - np.concatenate(xs["replay"]))
    comparison = dict(
        saved_engine=[meta["device"], meta["precision"]],
        replay_engine=["cpu", "fp32"],
        step=src["step"],
        full_schedule=src["full_schedule"],
        sha256=src["sha256"],
        max_abs=float(err.max()),
        mean_abs=float(err.mean()),
        changed_mpm=sum(not a["same_decisions"] for a in all_data),
        **{k: summarize(values[k], x) for k, x in xs.items()},
    )
    out.mkdir(exist_ok=True, parents=True)
    tag = f"gp_precision_{name}_{src['step']}"
    dump(out / (tag + ".json"), comparison)
    write_csv(out / (tag + ".csv"), all_data)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--folder", type=Path, default=Path("runs/short/results/gp"))
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("output/verification"))
    a = p.parse_args()
    check(a.checkpoint, a.folder, a.count, a.out)
