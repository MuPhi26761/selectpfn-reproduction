"""Check the first complete prediction panel without inferring results for unobserved repeats."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.data import DEFAULT_TEST, dataset, grid, seed
from selectpfn.report import write_csv

MODEL_HASH = "7baf93379aba600a4cfb5cae83e0c8d06a38610ddb3a2f28a85a7751cfa125fd"


def indexed(path, wanted):
    subset = {}
    for item in parts(path):
        key = item["key"]
        if key not in wanted:
            continue
        if key in subset:
            raise ValueError(f"Duplicate record {key} in {path}")
        subset[key] = item
    return subset


def summarize(records):
    out = []
    for field, values in {
        "all": ["all"],
        "design": "ABCD",
        "n": [100, 300],
        "p": [50, 200, 500],
        "rho": [0, 0.5, 0.8],
        "snr": [1, 5],
    }.items():
        for value in values:
            rows = [r for r in records if field == "all" or r[field] == value]

            def col(k):
                return np.array([r[k] for r in rows])

            def geo(k):
                return float(np.exp(np.mean(np.log(col(k)))))

            out.append(
                dict(
                    field=field,
                    group=value,
                    settings=len(rows),
                    test_rows=len(rows) * DEFAULT_TEST,
                    bma_tab=geo("bma_tab"),
                    oracle_tab_s0=geo("oracle_tab_s0"),
                    mpm_oracle=geo("mpm_oracle"),
                    bma_oracle=geo("bma_oracle"),
                    crps=float(col("crps").mean()),
                    unique=float(col("unique").mean()),
                    smaller=int((col("bma_tab") < 1).sum()),
                    above_105=int((col("bma_tab") > 1.05).sum()),
                    largest=float(col("bma_tab").max()),
                )
            )
    return out


def check(root, controls, out, optional=False):
    cases = {c.key: c for c in grid("prediction", 1)}
    if len(cases) != 144:
        raise ValueError("Invalid setting count")
    ranking = root / "main/main-0.jsonl"
    model = root / "prediction/main-0.jsonl"
    baseline = controls / "prediction/tab_all.jsonl"
    files = (ranking, model, baseline)
    if optional and not all(f.exists() for f in files):
        return None
    cached, predictions, tab = (indexed(f, cases) for f in files)
    if any(set(part) != set(cases) for part in [cached, predictions, tab]):
        if optional:
            return None
        raise ValueError("The first replicate is incomplete")
    for path in (ranking, model):
        info = json.loads(path.with_suffix(".meta.json").read_text())
        if info["sha256"] != MODEL_HASH or info["step"] != 36662 or info["full_schedule"]:
            raise ValueError("Different intermediate model")
        if path == model and info["draws"] != 64:
            raise ValueError("Expected 64 subset draws")
    rows = []
    checks = 0
    for key, case in cases.items():
        train, z, t = cached[key], predictions[key], tab[key]
        d = dataset(case)
        if len(d.test) != DEFAULT_TEST:
            raise ValueError("Unexpected test size")
        if any(v["fingerprint"] != d.fingerprint() for v in [train, z, t]):
            raise ValueError(f"Different training data for {key}")
        if any(v["test_fingerprint"] != d.test_fingerprint() for v in [z, t]):
            raise ValueError(f"Different held-out rows for {key}")
        if z["q"] != train["q"] or z["active"] != d.active.tolist() or z["indices"] != train["indices"]:
            raise ValueError(f"Different variable selection for {key}")
        if t["ensemble"] != 8 or z["draws"] != 64 or z["step"] != 36662:
            raise ValueError(f"Different comparison settings for {key}")
        rng = np.random.default_rng(seed(key, "bma"))
        q = np.asarray(z["q"])
        masks = rng.random((64, len(q))) < q
        if len(np.unique(masks, axis=0)) != z["unique"]:
            raise ValueError(f"Incorrect distinct subset count for {key}")
        checks += len(q)
        for result in [z, t]:
            if not math.isclose(result["ratio_noise"] * d.sigma, result["rmse"], rel_tol=1e-12):
                raise ValueError("Residual scale mismatch")
        if z["rmse"] != z["bma_rmse"] or not math.isclose(
            z["oracle_rmse"], z["oracle_noise"] * d.sigma, rel_tol=1e-12
        ):
            raise ValueError("Oracle or model average disagrees")
        rows.append(
            dict(
                key=key,
                design=case.design,
                n=case.n,
                p=case.p,
                rho=case.rho,
                snr=case.snr,
                test_fingerprint=d.test_fingerprint(),
                fingerprint=d.fingerprint(),
                bma=z["bma_rmse"],
                tab=t["rmse"],
                bma_tab=z["bma_rmse"] / t["rmse"],
                oracle_tab_s0=z["oracle_rmse"] / t["oracle_rmse"],
                mpm_oracle=z["mpm_rmse"] / z["oracle_rmse"],
                bma_oracle=z["bma_rmse"] / z["oracle_rmse"],
                crps=z["crps"],
                unique=z["unique"],
                mean_selected=float(masks.sum(1).mean()),
            )
        )
    summary = summarize(rows)
    proof = dict(
        scope="First replicate of each setting. Excluded from full-schedule comparisons.",
        step=36662,
        model=MODEL_HASH,
        settings=len(rows),
        repeats=1,
        required_repeats=50,
        held_out_rows=len(rows) * DEFAULT_TEST,
        verified_pips=checks,
        draws=len(rows) * 64,
        unique_subsets=sum(r["unique"] for r in rows),
        ensemble=8,
        overall=summary[0],
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "prediction_pairs.csv", rows)
    write_csv(out / "prediction_groups.csv", summary)
    (out / "prediction_pairs.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/interim/step-36662/results"))
    p.add_argument("--controls", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("output/verification"))
    p.add_argument("--optional", action="store_true")
    print(check(**vars(p.parse_args())))
