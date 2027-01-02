"""Reduce frozen SelectPFN scores to small, auditable gap-analysis inputs. No training.

Optional rebuild from the December measurement package plus the one complete
1% sweep collected before the pause. The public analysis uses the resulting
counts and scores directly and does not require either original file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from selectpfn.data import grid

ARCHIVE = Path("output/SelectPFN-records.zip")
ARCHIVE_HASH = "ca1a8ae7cd7fdd634e93d19d745532a31bd2ce0037b3d84f42300fb9ab43d95d"
EXTRA = Path("runs/omega-compact/results/sweep/omega-01-0.jsonl")
EXTRA_HASH = "886bfb3475fa55f80556123c570018e997492c0afdda895ea925b2488d098874"
PAPER = "runs/colab/studies-paper-cb09625c1219/paper/results/"
RUN = "runs/combined/r28-extremes/"
SUP = RUN + "supplements/"
DEST = Path("analysis/gaps/inputs")
FINAL = "b6a128ec38985f3d"
PROTOTYPE = "f9b6ca40fa7e5799"
OMEGA = {
    "omega-00-0": "70d2c01742198004",
    "omega-01-0": "4d141c3d9a6ea26b",
    "omega-30-0": "89641312d2f7d1be",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(path, rows):
    data = list(rows)
    require(len(data) > 0, f"Empty table {path}")
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def records(file):
    with file as f:
        for line in f:
            yield json.loads(line)


def table(file, study, model, step):
    cases = {c.key: c for c in grid(study)}
    rows = {}
    for row in records(file):
        k = row["key"]
        c = cases.pop(k)
        require(all(row[key] == v for key, v in c.metadata().items()), "Mismatched dataset " + k)
        require((row["step"], row["model"]) == (step, model), "Different checkpoint")
        q = np.array(row["q"])
        active = row["active"]
        require(q.shape == (row["columns"],) and np.all((0 <= q) & (q <= 1)), "Invalid scores")
        require(
            len(active) == len(set(active)) and 0 <= min(active) <= max(active) < len(q), "Invalid support"
        )
        require(np.flatnonzero(q > 0.5).tolist() == row["indices"], "Decision rule changed")
        rows[k] = row
    require(not cases, "Incomplete grid " + study)
    return rows


def ranking_blocks(q, active):
    """Sufficient counts at each positive recall jump, all tied scores enter together."""
    require(len(set(active)) == len(active) and len(active), "Empty or repeated support")
    q = np.array(q)
    values, hits = np.unique(q[active], return_counts=True)
    return [(int((q > v).sum()), int((q == v).sum()), int(m)) for v, m in zip(values[::-1], hits[::-1])]


def ranking_sample(archive, dest, anchors):
    out = []
    identities = {}
    for study in ("main", "low", "known", "prototype"):
        if study == "prototype":
            result = table(archive.open(SUP + "extended/main/main-0.jsonl"), "main", PROTOTYPE, 4000)
        else:
            result = table(archive.open(PAPER + study + "/main-0.jsonl"), study, FINAL, 80000)
        for k, r in sorted(result.items()):
            identity = (r["fingerprint"], r["active"], r["data_seed"])
            if study == "main":
                identities[k] = identity
            if study == "prototype":
                require(identities[k] == identity, "Non-paired prototype")
            elif r["design"] == "D" and r["rep"] < 2:
                anchors[study, k] = r
            blocks = ranking_blocks(r["q"], r["active"])
            # Store only the tie blocks that contain an active variable.
            out.append(
                dict(
                    study=study,
                    key=k,
                    columns=len(r["q"]),
                    selected=r["selected"],
                    true_selected=len(set(r["active"]) & set(r["indices"])),
                    positive_blocks=" ".join("%d/%d/%d" % b for b in blocks),
                )
            )
    emit(dest / "rank_blocks.csv", out)


def draw_sample(archive, dest, anchors):
    totals = defaultdict(lambda: np.zeros(8, dtype=int))
    counts = Counter()
    seen = set()
    for name in ("draws-80000", "draws-support-800"):
        source = SUP + f"trajectory/{name}/"
        raw = archive.read(source + "draws.jsonl")
        checks = json.loads(archive.read(source + "checks.json"))
        require(
            hashlib.sha256(raw).hexdigest() == checks["sha256"] and checks["model"][:16] == FINAL,
            "Unverified generator contrast",
        )
        for r in records(io.BytesIO(raw)):
            s, k = r["study"], r["key"]
            if s not in ("main", "support"):
                continue
            require((s, k) not in seen and (s, k) in anchors, "Unexpected matched key")
            seen.add((s, k))
            ref = anchors[s, k]
            pos = r["active"]
            require(pos == ref["active"] and len(pos) == 8, "Response variables changed")
            for seed, z in zip(range(65), r["draws"], strict=True):
                q = np.array(z["q"])
                require(q.shape == (ref["p"],) and np.all((0 <= q) & (q <= 1)), "Invalid draw")
                require(seed == z["seed"] and 0 <= z["max_error"] <= 1e-12, "Unpaired draw")
                if not seed:
                    require(
                        z["fingerprint"] == ref["fingerprint"] and np.array_equal(q, ref["q"]),
                        "Generator zero does not match the main run",
                    )
                # The 100/300-row main and support cases coincide. Count them once.
                idx = (seed, ref["n"], ref["rho"])
                totals[idx] += q[pos] > 0.5
                counts[idx] += 1
    require(len(seen) == 108 and set(counts.values()) == {12} and len(totals) == 585, "Unbalanced D grid")
    emit(
        dest / "generator_hits.csv",
        (
            dict(
                seed=s,
                n=n,
                rho=rho,
                cases=counts[s, n, rho],
                **{f"x{i + 1}": v for i, v in enumerate(totals[s, n, rho])},
            )
            for s, n, rho in sorted(totals)
        ),
    )


def interactions(q, active):
    """Return membership of x3,x4 in the six best scores with explicit boundary ties."""
    require(len(active) == 6 and len(set(active)) == 6, "Not design C")
    q = np.asarray(q)
    pair = q[active[2:4]]
    above = np.array([(q > a).sum() for a in pair])
    at_least = np.array([(q >= a).sum() for a in pair])
    misses = pair <= 0.5
    return dict(
        hits=int((~misses).sum()),
        ties=int((pair == 0.5).sum()),
        missed_inside=int((misses & (at_least <= 6)).sum()),
        missed_boundary=int((misses & (above < 6) & (at_least > 6)).sum()),
        missed_outside=int((misses & (above >= 6)).sum()),
        pair_sum=float(pair.sum()),
        top6_min=int((at_least <= 6).sum()),
        top6_max=int((above < 6).sum()),
        false_positives=int((q > 0.5).sum() - (q[active] > 0.5).sum()),
    )


def sweep_sample(archive, extra, dest):
    std = table(archive.open(PAPER + "sweep/main-0.jsonl"), "sweep", FINAL, 80000)
    out = []
    for method, model in {**OMEGA, "main-0": FINAL}.items():
        if method == "main-0":
            current = std
        else:
            file = (
                extra.open("rb")
                if method == "omega-01-0"
                else archive.open(SUP + f"omega-compact/sweep/{method}.jsonl")
            )
            current = table(file, "sweep", model, 40000)
        for k, r in sorted(current.items()):
            ref = std[k]
            require(
                all(r[f] == ref[f] for f in ("active", "fingerprint", "data_seed", "columns")),
                "Mismatched sweep cases",
            )
            require(r["method"] == method, "Model ID changed")
            obs = interactions(r["q"], r["active"])
            require(obs["hits"] == 2 * r["hit34"], "Different interaction labels")
            out.append(dict(model=method, n=r["n"], snr=r["snr"], rep=r["rep"], auprc=r["auprc"], **obs))
    emit(dest / "sweep_cases.csv", out)


def calibration_sample(archive, dest):
    frequency = Counter()
    active = Counter()
    seen = set()
    for r in records(archive.open(PAPER + "calibration/main-0.jsonl")):
        require(r["model"] == FINAL and r["step"] == 80000 and r["key"] not in seen, "Calibration key")
        seen.add(r["key"])
        n, p, q = r["n"], r["p"], r["q"]
        require(len(q) == p and 0 <= min(q) <= max(q) <= 1, "Invalid calibration probabilities")
        labels = (
            ("n=<100" if n < 100 else "n=100-299" if n < 300 else "n=>=300"),
            ("p=5-20" if p <= 20 else "p=21-100" if p <= 100 else "p=101-500"),
            "dependence=" + r["dep"],
        )
        for label in labels:
            frequency.update((label, x) for x in q)
            active.update((label, q[i]) for i in r["active"])
    require(seen == set(map(str, range(10000))), "Calibration panel incomplete")
    emit(
        dest / "calibration_scores.csv",
        (
            dict(stratum=k, score=q, count=frequency[k, q], active=active[k, q])
            for k, q in sorted(frequency)
        ),
    )


def gp_sample(archive, dest):
    exact = {r["key"]: r for r in records(archive.open(RUN + "results/numerics/gp.jsonl"))}
    rows = []
    for r in records(archive.open(SUP + "gp-compact/gp/gp-25k.jsonl")):
        ref = exact.pop(r["key"])
        require(
            all(r[f] == ref[f] for f in ("n", "p", "rep", "active"))
            and r["step"] == 25000
            and r["model"] == "b8b2c8f6c03578e7",
            "Different GP task or model",
        )
        q, pi = np.array(r["pip"]), np.array(ref["pip"])
        require(q.shape == pi.shape == (r["p"],) and np.array_equal(q > 0.5, r["mask"]), "Invalid MPM")
        # Posterior probabilities are sums over subsets. Float64 normalization
        # overshoots one by up to 5.1e-14 in this archive. Keep the saved values.
        require(
            np.all((q >= 0) & (q <= 1)) and np.all((pi >= -1e-12) & (pi <= 1 + 1e-12)),
            "Bad GP probabilities",
        )
        missed, added = (q <= 0.5) & (pi > 0.5), (q > 0.5) & (pi <= 0.5)
        close = abs(pi - 0.5) < 0.1
        rows.append(
            dict(
                task=r["key"],
                p=r["p"],
                near=close.sum(),
                oracle=(pi > 0.5).sum(),
                missed=missed.sum(),
                added=added.sum(),
                near_errors=(close & (missed | added)).sum(),
                mae=float(abs(q - pi).mean()),
            )
        )
    require(len(rows) == 2000 and not exact, "Incomplete GP grid")
    emit(dest / "gp_tasks.csv", rows)


def extract(archive_path=ARCHIVE, extra=EXTRA, dest=DEST):
    require(
        digest(archive_path) == ARCHIVE_HASH and digest(extra) == EXTRA_HASH, "Measurement version changed"
    )
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        anchors = {}
        ranking_sample(archive, dest, anchors)
        for row in records(archive.open(PAPER + "support/main-0.jsonl")):
            if row["design"] == "D" and row["rep"] < 2 and row["n"] == 800:
                require(row["model"] == FINAL and row["step"] == 80000, "Support checkpoint changed")
                anchors["support", row["key"]] = row
        draw_sample(archive, dest, anchors)
        sweep_sample(archive, extra, dest)
        calibration_sample(archive, dest)
        gp_sample(archive, dest)
    manifest = dict(
        archive_sha256=ARCHIVE_HASH,
        additional_omega_01_0_sha256=EXTRA_HASH,
        final_model=FINAL,
        prototype=PROTOTYPE,
        sweep_models=OMEGA,
        tables={f.name: digest(f) for f in sorted(dest.glob("*.csv"))},
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--extra", type=Path, default=EXTRA)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    extract(args.archive, args.extra, args.dest)
