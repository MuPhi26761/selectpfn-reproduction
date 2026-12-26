"""Independent, streaming audit of all datasets and scores in an experiment directory."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

from selectpfn.aggregate import N, expected
from selectpfn.comparability import equivalent, evidence_list
from selectpfn.data import REAL, SIZES, grid
from selectpfn.numerics import NUMERIC_N, OMEGAS, TOY_N, TOY_SD

RATE_FIELDS = {
    "auprc",
    "auroc",
    "tpr",
    "fnr",
    "fpr",
    "fdp",
    "exact",
    "null_share",
    "hit12",
    "hit34",
    "hit3",
    "hit4",
    "hit5",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    require(math.isclose(x, y, rel_tol=2e-10, abs_tol=2e-12), f"Got {x}, recomputed {y}")


def indices(xs, size):
    require(len(set(xs)) == len(xs) and all(0 <= j < size for j in xs), "Invalid column index set")
    return set(xs)


def plus_by_counting(w, level):
    # Different algorithm from selectpfn.knockoffs.plus. Sweep thresholds downwards
    # and keep the last admissible value. All ties enter at once.
    count = Counter(abs(v) for v in w if v > 0)
    null = Counter(-v for v in w if v < 0)
    n = k = 0
    chosen = math.inf
    for t in sorted(count.keys() | null.keys(), reverse=True):
        n += count[t]
        k += null[t]
        if (k + 1) * 100 <= level * max(1, n):
            chosen = t
    return {j for j, v in enumerate(w) if v >= chosen}


def ranking(q, active):
    # Compute AP from grouped thresholds. Count all positive-negative pairs for ROC.
    pos, neg = Counter(), Counter()
    for j, v in enumerate(q):
        (pos if j in active else neg)[v] += 1
    total = tp = 0
    area = auc = 0.0
    for score in sorted(pos.keys() | neg.keys(), reverse=True):
        a, b = pos[score], neg[score]
        area += a * (tp + a) / (total + a + b)
        auc += b * (tp + a / 2)
        total += a + b
        tp += a
    return area / tp, auc / (tp * (total - tp))


def prob(xs, p):
    require(len(xs) == p and all(-1e-10 <= v <= 1 + 1e-10 for v in xs), "Probability vector")


def check_selection(r, counts):
    p = r["columns"]
    for field in RATE_FIELDS & r.keys():
        require(0 <= r[field] <= 1 + 1e-12, "Invalid " + field)
    if "q" in r:
        prob(r["q"], p)
        if "indices" in r:
            require(r["indices"] == [j for j, x in enumerate(r["q"]) if x > 0.5], "Median model differs")
    if "indices" not in r:
        return
    chosen = indices(r["indices"], p)
    require(len(chosen) == r["selected"], "Wrong number selected")
    counts["selections_recomputed"] += 1
    if r["design"] == "Y":
        # At most 189 inputs before appending null copies.
        require(p % 2 == 0 and p // 2 <= REAL[r["source"]][2], "Invalid real design")
        extra = sum(j >= p // 2 for j in chosen)
        close(r["nulls"], extra)
        close(r["null_share"], extra / max(1, len(chosen)))
        return
    truth = indices(r["active"], p)
    require(len(truth) == SIZES[r["design"]], "Support size")
    found = len(truth & chosen)
    fp = len(chosen) - found
    close(r["tpr"], found / len(truth))
    close(r["fnr"], 1 - found / len(truth))
    close(r["fpr"], fp / (p - len(truth)))
    close(r["fdp"], fp / max(1, len(chosen)))
    close(r["exact"], int(chosen == truth))
    if r["design"] == "C":
        hits = [int(j in chosen) for j in r["active"]]
        for field, val in (
            ("hit12", sum(hits[:2]) / 2),
            ("hit34", sum(hits[2:4]) / 2),
            ("hit3", hits[2]),
            ("hit4", hits[3]),
            ("hit5", hits[4]),
        ):
            # The first classical-control logs store the mean for the pair
            # and both index sets, without duplicate individual hit flags.
            if field in {"hit3", "hit4"} and field not in r and "model" not in r:
                counts["legacy_individual_flags_recovered"] += 1
                continue
            close(r[field], val)
    if "q" in r and "auprc" in r:
        ap, roc = ranking(r["q"], truth)
        close(r["auprc"], ap)
        close(r["auroc"], roc)
        counts["rankings_recomputed"] += 1


def check_other(study, method, r, panel):
    if study == "calibration" or (study == "numerics" and method == "meta"):
        info = (r["n"], r["p"], tuple(r["active"]), r["family"], r["dep"])
        k = ("prior", r["key"])
        require(panel.setdefault(k, info) == info, "Calibration prior data differ")
        indices(r["active"], r["p"])
        if study == "calibration":
            prob(r["q"], r["p"])
    elif study == "gp" or (study == "numerics" and method in ("gp", "gpard", "dart")):
        size = r.get("p", len(r.get("mask", [])))
        require(6 <= size <= 12 and len(r["log_pred"]) == 32, "GP dimensions")
        require(panel.setdefault(("width", r["key"]), size) == size, "GP width mismatch")
        if "active" in r:
            indices(r["active"], size)
            info = (r["n"], tuple(r["active"]))
            require(panel.setdefault(("gp", r["key"]), info) == info, "GP task mismatch")
        if r.get("pip") is not None:
            prob(r["pip"], size)
            if study == "gp":
                require([v > 0.5 for v in r["pip"]] == r["mask"], "GP decision mismatch")
    elif study == "sign":
        require(r["flip_max"] >= 0 and r["naive_max"] >= 0, "Negative sign discrepancy")
    elif method == "toy":
        prob(r["pip"], len(OMEGAS))
        close(r["log_spurious_ratio"], r["logs"][1] - r["logs"][0])
        close(r["t"], r["n"] * 0.272 / r["sigma"] ** 2)
    elif method == "audit":
        require(0 <= r["active"] <= 40 and r["violations"] >= 0, "Audit task")
    elif method == "openml":
        require((r["openml"], r["p"]) == (REAL[r["source"]][0], REAL[r["source"]][2]), "OpenML metadata")


def panel_keys(study, method):
    if study == "numerics" and method == "toy":
        return {f"{n}/{s:g}/{i}": i for i, n, s in itertools.product(range(60), TOY_N, TOY_SD)}
    n = NUMERIC_N[method] if study == "numerics" else N[study]
    return {str(i): i for i in range(n)}


def num(v):
    x = float(v)
    require(math.isfinite(x), "Nonfinite number")
    return x


def audit(root, verify_rounding=False):
    proofs = {} if verify_rounding else None
    counts = Counter()
    fingerprints = {}
    tests = {}
    panel = {}
    logs = []
    for study in (*N, "numerics"):
        folder = root / study
        if not folder.exists():
            continue
        normal = study not in ("numerics", "calibration", "gp", "sign")
        cases = {}
        if normal:
            for i, c in enumerate(grid("support" if study == "support_predict" else study)):
                for tag in ("/exact", "/second") if study == "knockoff" else ("",):
                    cases[c.key + tag] = (i, c, str(c.rng_seed))
        by_method = {}
        for path in sorted(folder.glob("*.jsonl")):
            method = path.name.split(".")[0]
            meta_file = path.with_suffix(".meta.json")
            meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
            if study != "numerics":
                require(
                    (meta.get("study"), meta.get("method")) == (study, method),
                    f"Missing or invalid metadata for {path}",
                )
            keys = panel_keys(study, method) if not normal else {}
            shard = re.search(r"\.(\d+)-of-(\d+)\.jsonl$", path.name)
            slot, width = map(int, shard.groups()) if shard else (0, 1)
            done = by_method.setdefault(method, set())
            digest = hashlib.sha256()
            rows = 0
            with path.open("rb") as f:
                for line in f:
                    if not line.endswith(b"\n"):
                        raise ValueError(f"Incomplete row at {path}")
                    digest.update(line)
                    rows += 1
                    try:
                        r = json.loads(line, parse_constant=num, parse_float=num)
                        k = r["key"]
                        require(k not in done, "Duplicated dataset")
                        done.add(k)
                        require(r.get("method", method) == method, "Mixed method")
                        if meta.get("sha256"):
                            require(
                                (r["model"], r["step"]) == (meta["sha256"][:16], meta["step"]),
                                "Model digest",
                            )
                        if normal:
                            i, c, s = cases[k]
                            require(
                                c.rep < dict(tab_perm=10, tab_shap=20).get(method, 10**9),
                                "Excess replicates",
                            )
                            require(
                                all(
                                    r[f] == getattr(c, f)
                                    for f in ("design", "n", "p", "rho", "snr", "source", "rep")
                                ),
                                "Case metadata",
                            )
                            require(s == r["data_seed"], "RNG identity")
                            require(re.fullmatch(r"[a-f0-9]{24}", r["fingerprint"]), "Training fingerprint")
                            fingerprint = r["fingerprint"]
                            if c.key in fingerprints:
                                counts["paired_training_checks"] += 1
                            first = fingerprints.setdefault(c.key, fingerprint)
                            require(
                                equivalent(c.key, first, fingerprint, proofs),
                                f"Different input matrices for {k}",
                            )
                            if first != fingerprint:
                                counts["verified_training_rounding"] += 1
                            if "rmse" in r:
                                require(r["rmse"] >= 0, "RMSE")
                                if "test_fingerprint" in r:
                                    key = r["test_fingerprint"]
                                    first_test = tests.setdefault(c.key, key)
                                    require(
                                        equivalent(c.key, first_test, key, proofs, test=True),
                                        "Test data mismatch",
                                    )
                                    if first_test != key:
                                        counts["verified_test_rounding"] += 1
                                    counts["test_fingerprints_present"] += 1
                                else:
                                    counts["legacy_test_fingerprints_absent"] += 1
                            if study == "knockoff":
                                require(
                                    len(r["w"]) == r["p"] and k.endswith("/" + r["type"]),
                                    "Knockoff identity",
                                )
                                active = indices(r["active"], r["p"])
                                require(len(active) == SIZES[c.design], "Knockoff support")
                                for alpha in (10, 20):
                                    chosen = plus_by_counting(r["w"], alpha)
                                    close(r[f"fdr_{alpha}"], len(chosen - active) / max(1, len(chosen)))
                                    close(r[f"power_{alpha}"], len(chosen & active) / len(active))
                                    counts["thresholds_recomputed"] += 1
                            else:
                                check_selection(r, counts)
                        else:
                            i = keys[k]
                            check_other(study, method, r, panel)
                        require(i % width == slot, "Wrong shard")
                    except (ValueError, TypeError, KeyError, IndexError) as e:
                        raise ValueError(f"{path}:{rows} {e}") from e
            logs.append(dict(file=str(path.relative_to(root)), records=rows, sha256=digest.hexdigest()))
        for method, done in by_method.items():
            n = expected(study, method)
            require(len(done) <= n, f"Extra rows in {study}/{method}")
            counts["grids_audited"] += 1
            counts["complete_grids"] += int(len(done) == n)
            counts["records"] += len(done)
    require(counts["records"] > 0, "No experiments found")
    return dict(
        counters=dict(counts),
        unique_benchmark_datasets=len(fingerprints),
        files=logs,
        rounding_witnesses=evidence_list(proofs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--verify-rounding", action="store_true")
    p.add_argument("--out", type=Path, default=Path("output/verification/records.json"))
    args = p.parse_args()
    result = audit(args.root, args.verify_rounding)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counters"], indent=2))
