"""Audit Table 13 for the verified 36,662-step checkpoint only."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from scripts.paired_prediction import MODEL_HASH
from selectpfn.bench import parts
from selectpfn.data import dataset, grid, seed
from selectpfn.report import write_csv


def summarize(rows, name):
    n = len(rows)

    def mean(key):
        return math.fsum(r[key] for r in rows) / n

    def ratio(key):
        return math.exp(math.fsum(math.log(r[key] / r["tab"]) for r in rows) / n)

    nulls = sum(r["nulls"] for r in rows)
    selected = sum(r["selected"] for r in rows)
    return dict(
        group=name,
        datasets=n,
        held_out=sum(r["test_n"] for r in rows),
        selected=mean("selected"),
        nulls=mean("nulls"),
        null_share=mean("share"),
        pooled_share=nulls / max(selected, 1),
        total_selected=selected,
        total_nulls=nulls,
        no_selection=sum(r["selected"] == 0 for r in rows),
        any_null=sum(r["nulls"] > 0 for r in rows),
        tab_ratio=ratio("bma"),
        mpm_ratio=ratio("mpm"),
        bma_better=sum(r["bma"] < r["tab"] for r in rows),
        averaged_better=sum(r["bma"] < r["mpm"] for r in rows),
        bma=mean("bma"),
        tab=mean("tab"),
        mpm=mean("mpm"),
    )


def intervals(rows, draws=2000):
    """Resample whole case pairs in fixed order, preserving their shared test data."""
    answer = {}
    values = {
        "null_share": [z["share"] for z in rows],
        "tab_ratio": [math.log(z["bma"] / z["tab"]) for z in rows],
        "mpm_ratio": [math.log(z["mpm"] / z["tab"]) for z in rows],
        "bma_mpm": [math.log(z["bma"] / z["mpm"]) for z in rows],
    }
    for key, v in values.items():
        rng = np.random.default_rng(seed("bootstrap", (13, "main-0", key)))
        indices = rng.integers(len(v), size=(draws, len(v)), dtype=np.int32)
        means = np.take(v, indices).mean(1)
        bounds = np.percentile(means, [2.5, 97.5])
        triple = np.r_[math.fsum(v) / len(v), bounds]
        if key != "null_share":
            triple = np.exp(triple)
        answer[key] = dict(zip(("estimate", "lo", "hi"), triple.tolist(), strict=True))
    return answer


def audit(root, controls, out, report=None, optional=False, replay=None):
    name = root / "response/main-0.jsonl"
    control = controls / "response/tab_all.jsonl"
    if optional and not all(x.is_file() for x in (name, control)):
        return
    primary, baseline = list(parts(name)), list(parts(control))
    if optional and min(len(primary), len(baseline)) < 350:
        return
    cases = {c.key: c for c in grid("response")}
    if len(cases) != 350 or any(
        len(run) != 350 or set(r["key"] for r in run) != set(cases) for run in (primary, baseline)
    ):
        raise ValueError("Expected the complete set of paired real responses")
    meta = json.loads(name.with_suffix(".meta.json").read_text())
    if meta["sha256"] != MODEL_HASH or meta["full_schedule"] or meta["step"] != 36662:
        raise ValueError("Unrecognized intermediate model")
    tab = {r["key"]: r for r in baseline}
    historical = {r["key"] for r in baseline if not r.get("test_fingerprint")}
    repeats = {}
    if replay and replay.is_file():
        for r in parts(replay):
            key = r["key"]
            if key not in historical or key in repeats:
                raise ValueError("Unexpected or duplicate reference recheck")
            for field in ("method", "method_seed", "backend", "precision", "ensemble", "fingerprint"):
                if tab[key][field] != r[field]:
                    raise ValueError(f"Different reference setting {field} at {key}")
            repeats[key] = r
    rows = []
    for r in sorted(primary, key=lambda x: x["key"]):
        c = cases[r["key"]]
        ref = tab[c.key]
        d = dataset(c)
        t, v = d.fingerprint(), d.test_fingerprint()
        if r["fingerprint"] != t or ref["fingerprint"] != t or r["test_fingerprint"] != v:
            raise ValueError("Different dataset " + c.key)
        if ref.get("test_fingerprint", v) != v:
            raise ValueError("Different reference test rows")
        repeat = repeats.get(c.key)
        if repeat and (repeat["test_fingerprint"] != v or not math.isfinite(repeat["rmse"])):
            raise ValueError("Different reference rerun")
        if r["model"] != MODEL_HASH[:16] or r["step"] != 36662 or r["draws"] != 64 or ref["ensemble"] != 8:
            raise ValueError("Checkpoint or ensemble mismatch")
        q = np.asarray(r["q"], dtype=float)
        p = d.null_start
        if q.shape != (d.X.shape[1],) or len(q) != p + min(p, 500 - p) or not np.all((q >= 0) & (q <= 1)):
            raise ValueError("Invalid scores")
        for matrix in (d.X, d.test):
            if not np.array_equal(np.sort(matrix[:, p:], axis=0), np.sort(matrix[:, : len(q) - p], axis=0)):
                raise ValueError("Appended columns do not preserve the original marginals")
        selected = np.flatnonzero(q > 0.5).tolist()
        nulls = sum(j >= p for j in selected)
        share = nulls / max(1, len(selected))
        if (selected, len(selected), nulls, share) != (
            r["indices"],
            r["selected"],
            r["nulls"],
            r["null_share"],
        ):
            raise ValueError("Different variable selection " + c.key)
        gen = np.random.default_rng(seed(c.key, "bma"))
        draws = gen.random((64, len(q))) < q
        if len(np.unique(draws, axis=0)) != r["unique"]:
            raise ValueError("Different subset draw sequence")
        if r["rmse"] != r["bma_rmse"] or not all(
            math.isfinite(z) and z > 0 for z in (r["rmse"], r["mpm_rmse"], ref["rmse"])
        ):
            raise ValueError("Invalid error")
        rows.append(
            dict(
                key=c.key,
                source=c.source,
                n=c.n,
                columns=len(q),
                test_n=len(d.test),
                training=t,
                test=v,
                reference_test_recorded=bool(ref.get("test_fingerprint")),
                repeat_rmse=repeat["rmse"] if repeat else "",
                selected=len(selected),
                nulls=nulls,
                share=share,
                bma=r["bma_rmse"],
                mpm=r["mpm_rmse"],
                tab=ref["rmse"],
                distinct=r["unique"],
            )
        )
    total = summarize(rows, "all")
    sources = sorted({r["source"] for r in rows})
    table = [total]
    for source in sources:
        subgroup = [r for r in rows if r["source"] == source]
        table.append(summarize(subgroup, source))
        for n in sorted({r["n"] for r in subgroup}):
            table.append(summarize([r for r in subgroup if r["n"] == n], source + "-" + str(n)))
    tec = next(r for r in table if r["group"] == "tecator")
    without = summarize([r for r in rows if r["source"] != "tecator"], "excl-tecator")
    table.append(without)
    frac = tec["datasets"] * math.log(tec["tab_ratio"]) / (len(rows) * math.log(total["tab_ratio"]))
    bands = intervals(rows)
    if report:
        with (report / "comparison.csv").open() as f:
            paired = {
                (r["metric"], r["statistic"]): float(r["measured"])
                for r in csv.DictReader(f)
                if r["table"] == "13" and r["row"] == "main-0"
            }
        for key in ("selected", "nulls", "null_share", "tab_ratio"):
            if not math.isclose(total[key], paired[key, "estimate"], abs_tol=1e-12, rel_tol=0):
                raise ValueError("Different Table 13 estimate " + key)
        for key in ("null_share", "tab_ratio"):
            for stat in ("lo", "hi"):
                if not math.isclose(bands[key][stat], paired[key, stat], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Different Table 13 interval {key} {stat}")
    residuals = [abs(r["rmse"] - tab[k]["rmse"]) for k, r in repeats.items()]
    proof = dict(
        sha256=MODEL_HASH,
        step=36662,
        checked_report=bool(report),
        summary=total,
        intervals=bands,
        permuted_columns=sum(r["columns"] // 2 for r in rows),
        draws=64 * len(rows),
        training_matches=len(rows),
        model_test_matches=len(rows),
        reference_test_matches=sum(r["reference_test_recorded"] for r in rows),
        original_missing=len(historical),
        reference_retested=len(repeats),
        reference_exact=sum(d == 0 for d in residuals),
        max_absolute_difference=max(residuals, default=None),
        tecator_log_fraction=frac,
        tecator_excluded_ratio=without["tab_ratio"],
    )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "intermediate_response_cases.csv", rows)
    write_csv(out / "intermediate_response_groups.csv", table)
    (out / "intermediate_response.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/interim/step-36662/results"))
    parser.add_argument("--controls", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--replay", type=Path, default=Path("runs/tab-replay/results/response/tab_all.jsonl")
    )
    parser.add_argument("--optional", action="store_true")
    audit(**vars(parser.parse_args()))
