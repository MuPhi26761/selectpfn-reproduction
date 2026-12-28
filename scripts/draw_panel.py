"""Replay design D AUPRCs from inclusion probabilities, without loading model weights.

The original audit regenerates covariates, response noise and assignments. Here
the audit's record hash and the paired probability vectors bind every contrast
to the exact same datasets as the standard run, including retained real columns.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from scripts import weight_draws as draws
from scripts.learning_curve import check_header, data_rows, match_cases
from selectpfn.data import grid
from selectpfn.report import write_csv

STEPS = (36662, 80000)
RESULTS = "design_D_by_weight.csv"
SUMMARY = "design_D_sensitivity.csv"
MATCHED = "design_D_paired.csv"
RECOVERY = "design_D_recovery.csv"
FILES = ("config.json", "checks.json", "draws.jsonl")


def freeze(
    trajectory,
    base=Path("output/verification/response_draws"),
    final=Path("runs/draws-80000"),
    support=Path("runs/draws-support-800"),
):
    """An incomplete run is never added to a frozen snapshot."""
    for k, src, dest in (
        (36662, base, trajectory / "draws-36662"),
        (80000, final, trajectory / "draws-80000"),
        (80000, support, trajectory / "draws-support-800"),
    ):
        if not (src / "checks.json").is_file():
            continue
        if not (trajectory / f"step-{k}/identity.json").is_file():
            raise ValueError(f"Missing primary dataset identities at {k}")
        if src == support and not (trajectory / "draws-80000").is_dir():
            raise ValueError("The support diagnostic requires the original design D audit")
        dest.mkdir()
        for name in FILES:
            shutil.copyfile(src / name, dest / name)


def sample(row, ref):
    """Use actual retained columns in the known-truth tasks."""
    p = int(ref["columns"])
    active = ref["active"]
    if (
        len(active) != 8
        or len(set(active)) != 8
        or any(type(i) is not int or i < 0 or i >= p for i in active)
        or active != row["active"]
        or p != len(ref["q"])
        or len(row["draws"]) != len(draws.SEEDS)
    ):
        raise ValueError("Inconsistent design D columns or missing draws")
    truth = np.isin(np.arange(p), active)
    fingerprints, scores = [], []
    for seed, item in zip(draws.SEEDS, row["draws"], strict=True):
        q = np.asarray(item["q"], dtype=float)
        if (
            item["seed"] != seed
            or not 0 <= item["max_error"] <= 1e-12
            or not re.fullmatch("[0-9a-f]{24}", item["fingerprint"])
            or q.shape != (p,)
            or not np.isfinite(q).all()
            or np.any((q < 0) | (q > 1))
        ):
            raise ValueError("Invalid design D sensitivity row")
        if seed == 0 and (item["fingerprint"] != ref["fingerprint"] or not np.array_equal(q, ref["q"])):
            raise ValueError("Design D anchor differs from standard predictions")
        scores.append(float(average_precision_score(truth, q)))
        fingerprints.append(item["fingerprint"])
    if abs(scores[0] - ref["auprc"]) > 1e-12 or len(set(fingerprints)) != len(draws.SEEDS):
        raise ValueError("Inconsistent D anchor or duplicate response")
    return scores, fingerprints


def read_audit(folder, anchor, k, studies=draws.STUDIES):
    identity = json.loads((anchor / "identity.json").read_text())
    meta = json.loads((folder / "config.json").read_text())
    proof = json.loads((folder / "checks.json").read_text())
    records = (folder / "draws.jsonl").read_bytes()
    if (
        k not in STEPS
        or identity["step"] != k
        or not draws.valid_model(meta["model"], identity)
        or meta["first_replicates"] != 2
        or meta["seeds"] != list(draws.SEEDS)
        or meta["studies"] != list(studies)
        or proof["step"] != k
        or proof["model"] != identity["weights"]
        or proof["cases"] != len(draws.plan(studies))
        or proof["fits"] != proof["cases"] * len(draws.SEEDS)
        or proof["changed_on_same_draw"] != 0
        or not 0 <= proof["max_standardized_noise_difference"] <= 1e-12
        or hashlib.sha256(records).hexdigest() != proof["sha256"]
        or not records.endswith(b"\n")
    ):
        raise ValueError(f"Invalid design D audit at {k}")
    refs = draws.evidence(anchor, identity, studies)
    if sum(len(r["q"]) for r in refs.values()) != proof["same_draw_probability_checks"]:
        raise ValueError("Mismatched design D probability count")
    for study in studies:
        settings = json.loads((anchor / study / "main-0.meta.json").read_text())
        check_header(settings, k, study, identity)
        if any(settings[key] != value for key, value in meta["model"].items()):
            raise ValueError(f"Mismatched model for {study} at {k}")
    return refs, records.splitlines()


def four_designs(study, rows, means):
    """Recombine D and the unchanged designs on exactly the first two repeats."""
    plan = {c.key: c.metadata() for c in grid(study, reps=2)}
    by_id = {}
    for row in rows:
        if row["key"] not in plan:
            continue
        key = row["key"]
        if key in by_id or any(row[k] != v for k, v in plan[key].items()):
            raise ValueError("Repeated or inconsistent evaluation case")
        if not 0 <= row["auprc"] <= 1:
            raise ValueError("Invalid average precision")
        by_id[key] = row
    if set(by_id) != set(plan) or set(means) != set(draws.SEEDS):
        raise ValueError("Missing designs or response functions")
    values = {d: [by_id[key]["auprc"] for key, spec in plan.items() if spec["design"] == d] for d in "ABCD"}
    if any(len(part) * 4 != len(plan) for part in values.values()) or not np.isclose(
        np.mean(values["D"]), means[0], atol=1e-12, rtol=0
    ):
        raise ValueError("The fixed D network does not match the two-repeat panel")
    abc = np.mean([values[d] for d in "ABC"])
    combined = {}
    for seed, point in means.items():
        if not 0 <= point <= 1:
            raise ValueError("Invalid D estimate")
        combined[seed] = (3 * abc + point) / 4
    if not np.isclose(np.mean([r["auprc"] for r in by_id.values()]), combined[0], atol=1e-12, rtol=0):
        raise ValueError("Original average precision cannot be recovered")
    return combined


def paired_progress(trajectory, per_seed):
    """A fixed response function defines a pair across the two training steps."""
    contexts = {}
    for row in per_seed:
        key = row["step"], row["study"]
        seed = row["seed"]
        seeds = contexts.setdefault(key, {})
        if seed in seeds:
            raise ValueError("Repeated response network")
        seeds[seed] = row["auprc"]
    if set(contexts) != {(k, study) for k in STEPS for study in draws.STUDIES}:
        raise ValueError("Both checkpoints must cover all three studies")
    result = []
    for study in draws.STUDIES:
        inputs, scores = [], []
        for k in STEPS:
            anchor = trajectory / f"step-{k}"
            identity = json.loads((anchor / "identity.json").read_text())
            sample = data_rows(anchor, k, study, identity)
            inputs.append(sample)
            scores.append(four_designs(study, sample, contexts[k, study]))
        match_cases(study, *inputs)
        first, last = STEPS
        for seed in draws.SEEDS:
            a, b = [contexts[k, study][seed] for k in STEPS]
            x, y = [s[seed] for s in scores]
            result.append(
                dict(
                    study=study,
                    seed=seed,
                    cases=sum(1 for _ in grid(study, reps=2)),
                    baseline=first,
                    step=last,
                    d_before=a,
                    d_after=b,
                    d_change=b - a,
                    all_before=x,
                    all_after=y,
                    all_change=y - x,
                )
            )
    return result


def exact_draws(row, reference, sizes=(100, 300)):
    """Reconstruct the strict support rule on the 65 already audited response networks."""
    truth = set(row["active"])
    if (
        row["key"] != reference["key"]
        or reference["design"] != "D"
        or reference["n"] not in sizes
        or reference["active"] != row["active"]
        or reference["fingerprint"] != row["draws"][0]["fingerprint"]
        or reference["q"] != row["draws"][0]["q"]
        or len(truth) != 8
        or not truth <= set(range(reference["p"]))
        or tuple(x["seed"] for x in row["draws"]) != draws.SEEDS
    ):
        raise ValueError("Design D response panel does not match the final support study")
    q = np.array([d["q"] for d in row["draws"]], dtype=float)
    if q.shape != (len(draws.SEEDS), reference["p"]) or not np.all((q >= 0) & (q <= 1)):
        raise ValueError("Invalid design D recovery probabilities")
    mask = np.isin(np.arange(reference["p"]), row["active"])
    success = np.all((q > 0.5) == mask, axis=1)
    if success[0] != reference["exact"]:
        raise ValueError("Design D support anchor changed")
    return success


def recovery(trajectory, primary, out):
    """Reuse the overlapping main cases and include the 800-row audit only once complete."""
    from scripts.budget_panel import selected

    folder = trajectory / "draws-80000"
    if not folder.is_dir():
        return
    _, lines = read_audit(folder, trajectory / "step-80000", 80000)
    data = {n: [] for n in (100, 300)}
    keys = [c.key for study, c in draws.plan() if study == "main"]
    header, records = selected(primary, "support", "main-0", keys)
    identity = json.loads((trajectory / "step-80000/identity.json").read_text())
    check_header(header, 80000, "support", identity)
    if len(keys) != 72 or set(records) != set(keys):
        raise ValueError("Incomplete design D overlap with the final support study")
    for raw, (study, c) in zip(lines, draws.plan(), strict=True):
        if study == "main":
            ref = json.loads(records[c.key])
            if ref["n"] != c.n or ref["p"] != c.p or ref["rep"] != c.rep:
                raise ValueError("Wrong design D simulation parameters")
            data[c.n].append(exact_draws(json.loads(raw), ref))
    extra = trajectory / "draws-support-800"
    if extra.is_dir():
        refs, runs = read_audit(extra, trajectory / "step-80000", 80000, draws.SUPPORT)
        additional = draws.plan(draws.SUPPORT)
        wanted = [case.key for _, case in additional]
        meta, support = selected(primary, "support", "main-0", wanted)
        if header != meta or len(wanted) != 36 or set(wanted) & set(keys) or set(wanted) != set(support):
            raise ValueError("Wrong set of additional 800-row design D cases")
        data[800] = []
        for raw, (study, c) in zip(runs, additional, strict=True):
            row, ref = json.loads(raw), json.loads(support[c.key])
            if row["study"] != study or row["key"] != c.key or ref["n"] != c.n or ref["rep"] != c.rep:
                raise ValueError("Unexpected 800-row response network task")
            sample(row, refs[study, c.key])
            data[800].append(exact_draws(row, ref, (800,)))
    result = []
    for n, tests in data.items():
        if len(tests) != 36:
            raise ValueError("Unbalanced design D overlap")
        for seed, count in zip(draws.SEEDS, np.sum(tests, axis=0), strict=True):
            result.append(dict(n=n, seed=seed, cases=len(tests), exact=int(count), rate=count / len(tests)))
    write_csv(out / RECOVERY, result)


def evaluate(trajectory, out):
    """Condition on a single response network across all cases for each seed."""
    per_seed, summary, panels = [], [], []
    prior = None
    for k in STEPS:
        folder = trajectory / f"draws-{k}"
        if not folder.is_dir():
            continue
        refs, lines = read_audit(folder, trajectory / f"step-{k}", k)
        data = {study: [] for study in draws.STUDIES}
        fingerprints = []
        for raw, (study, c) in zip(lines, draws.plan(), strict=True):
            row = json.loads(raw)
            if (row["study"], row["key"]) != (study, c.key):
                raise ValueError("Unexpected order of design D tasks")
            scores, ids = sample(row, refs[study, c.key])
            data[study].append(scores)
            fingerprints.append((ids, row["active"]))
        if prior is not None and prior != fingerprints:
            raise ValueError("Design D response draws changed between checkpoints")
        prior = fingerprints
        for study, cases in data.items():
            means = np.mean(cases, axis=0)
            for seed, value in zip(draws.SEEDS, means, strict=True):
                per_seed.append(dict(step=k, study=study, seed=seed, cases=len(cases), auprc=value))
            alt, original = means[1:], means[0]
            p05, p50, p95 = np.percentile(alt, [5, 50, 95])
            summary.append(
                dict(
                    step=k,
                    study=study,
                    cases=len(cases),
                    original=original,
                    alternatives=len(alt),
                    mean=alt.mean(),
                    sd=alt.std(ddof=1),
                    p05=p05,
                    median=p50,
                    p95=p95,
                    higher=int(np.sum(alt > original)),
                    mean_change=alt.mean() - original,
                )
            )
        panels.append(
            dict(panel=f"response_weights_{k}", cases=len(lines), planned=len(draws.plan()), complete=True)
        )
    if summary:
        write_csv(out / RESULTS, per_seed)
        write_csv(out / SUMMARY, summary)
        if len(panels) == len(STEPS):
            write_csv(out / MATCHED, paired_progress(trajectory, per_seed))
    return panels
