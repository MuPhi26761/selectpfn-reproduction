"""Extend the eight-estimator Table 20 control in complete 48-setting replicates.

The original balanced study remains a separate input. Keep its exact bytes when
continuing on the same backend. A partially evaluated replicate is never used
in a Table 3 or Table 20 aggregate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

from scripts.budget_panel import put, selected
from selectpfn.data import grid, seed

STUDY, METHOD = "low", "tab_shap"
HEADER = dict(study=STUDY, method=METHOD, options={}, ensemble=8, device="mlx", precision="fp32")
ROOT = Path("runs/tab-shap-8/results")
REPS, SETTINGS = 20, 48
RELATIVE = Path(STUDY) / (METHOD + ".jsonl")


def inspect(source, *, live=False):
    """Verify every complete line, even in the middle of the final replicate."""
    cases = {c.key: c.metadata() for c in grid(STUDY, REPS)}
    if len(cases) != SETTINGS * REPS:
        raise ValueError("Check the registered Table 20 study size")
    path = source / RELATIVE
    files = list(path.parent.glob(METHOD + ".*.jsonl"))
    if files:
        raise ValueError("Expected one contiguous SHAP study")
    if not path.exists():
        return {}
    # Read a stable prefix once. New rows may be appended during a snapshot.
    prefix = path.read_bytes()
    if not prefix.endswith(b"\n") and prefix:
        if not live:
            raise ValueError("Unfinished SHAP result in a frozen study")
        prefix = prefix[: prefix.rfind(b"\n") + 1]
    if json.loads(path.with_suffix(".meta.json").read_bytes()) != HEADER:
        raise ValueError("TabPFN SHAP requires the original eight-estimator protocol")
    lines = prefix.splitlines(keepends=True)
    if len(lines) > len(cases):
        raise ValueError("Too many SHAP cases")
    raw = {}
    for (key, meta), line in zip(cases.items(), lines, strict=False):
        row = json.loads(line)
        if (
            any(row.get(k) != v for k, v in meta.items())
            or row.get("method") != METHOD
            or row.get("method_seed") != str(seed(key, METHOD) % (2**31 - 1))
            or (row.get("backend"), row.get("precision"), row.get("ensemble")) != ("mlx", "fp32", 8)
            or row.get("packed_shap")
            or not row.get("fingerprint")
            or not (0 <= row["auprc"] <= 1 and 0 <= row["auroc"] <= 1)
        ):
            raise ValueError(f"Different case, split or SHAP protocol at {key}")
        raw[key] = line
    return raw


def checked(initial, live, *, reading=False):
    original = inspect(initial)
    if len(original) != SETTINGS:
        raise ValueError("Expected the complete first SHAP replicate")
    latest = inspect(live, live=reading)
    if latest and any(latest.get(k) != v for k, v in original.items()):
        raise ValueError("The initial SHAP measurements have changed")
    return original, latest


def primary_control(initial, live, dest):
    """Carry only the largest contiguous balanced panel to the eight-estimator report."""
    original, raw = checked(initial, live, reading=True)
    reps = len(raw) // SETTINGS
    if reps <= 1:
        return 0
    keys = list(raw)[: reps * SETTINGS]
    put(dest, STUDY, METHOD, HEADER, {k: raw[k] for k in keys})
    frozen = inspect(dest)
    if len(frozen) != len(keys) or any(frozen[k] != line for k, line in original.items()):
        raise ValueError("Frozen Table 20 control does not preserve the first replicate")
    return reps


def compare(model_root, controls):
    """Verify pairing to the final standard before reporting a difference."""
    raw = inspect(controls)
    if not raw or len(raw) % SETTINGS:
        raise ValueError("Incomplete SHAP replicate")
    header, model = selected(model_root, STUDY, "main-0", raw)
    if (
        not header
        or header["step"] != 80000
        or not header["full_schedule"]
        or header["config"]["seed"] != 0
        or list(raw) != list(model)
    ):
        raise ValueError("Missing or different standard model")
    from selectpfn.statistics import bootstrap, signed

    diffs, shap = [], []
    for key in sorted(raw):
        a, b = json.loads(model[key]), json.loads(raw[key])
        if (
            a["model"] != header["sha256"][:16]
            or a["step"] != 80000
            or a["method"] != "main-0"
            or not 0 <= a["auprc"] <= 1
            or a["fingerprint"] != b["fingerprint"]
        ):
            raise ValueError(f"Different input or model for {key}")
        diffs.append(a["auprc"] - b["auprc"])
        shap.append(b["auprc"])
    return dict(
        cases=len(raw),
        shap=math.fsum(shap) / len(raw),
        wins=sum(d > 0 for d in diffs),
        ties=sum(d == 0 for d in diffs),
        losses=sum(d < 0 for d in diffs),
        **bootstrap(diffs, (20, "main-0-vs-tab_shap", "delta")),
        wilcoxon_p=signed(diffs),
    )


def verify_report(result, file):
    """Reconcile the direct calculation with both headline tables, before Holm correction."""
    n = result["cases"]
    expected = {
        ("3", "tab_shap", "auprc", "estimate"): result["shap"],
        ("3", "tab_shap", "count", "estimate"): n,
        ("20", "main-0-vs-tab_shap", "count", "estimate"): n,
        ("20", "main-0-vs-tab_shap", "p", "estimate"): result["wilcoxon_p"],
    }
    for k in ("estimate", "lo", "hi"):
        expected["20", "main-0-vs-tab_shap", "delta", k] = result[k]
    with file.open(newline="") as stream:
        seen = set()
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in ("table", "row", "metric", "statistic"))
            if key not in expected:
                continue
            if (
                key in seen
                or int(r["available"]) != n
                or int(r["expected"]) != SETTINGS * REPS
                or not math.isclose(float(r["measured"]), expected[key], rel_tol=1e-12)
            ):
                raise ValueError(f"Different SHAP result in the main report at {key}")
            seen.add(key)
    if seen != set(expected):
        raise ValueError("Incomplete SHAP report")


def extend(reps, minutes, *, initial=Path("results"), live=ROOT):
    if not 1 <= reps <= REPS or not 0 <= minutes <= 900:
        raise ValueError("Use 1 to 20 repeats and at most 900 minutes per run")
    from selectpfn.bench import recover, run

    path = live / RELATIVE
    if minutes:
        if (
            os.getenv("TAB_DEVICE") != "mlx"
            or os.getenv("TAB_ENSEMBLE", "8") != "8"
            or os.getenv("TAB_METAL_PRECISION", "fp32") != "fp32"
            or os.getenv("TAB_PACKED_SHAP") == "1"
            or os.getenv("TAB_CHUNK_CELLS", "60000") != "60000"
            or os.getenv("MLX_ENABLE_TF32", "0") != "0"
        ):
            raise ValueError("Use the original precision, chunk size and SHAP implementation")
        if path.exists():
            recover(path)
    original, latest = checked(initial, live)
    print("SHAP verified", len(latest or original), "target", reps * SETTINGS, flush=True)
    if not minutes or len(latest or original) >= reps * SETTINGS:
        return
    if not path.exists():
        put(live, STUDY, METHOD, HEADER, original)
    if inspect(live) != (latest or original):
        raise ValueError("Check initial SHAP result transfer")
    run(STUDY, METHOD, reps=reps, root=live, minutes=minutes)
    _, completed = checked(initial, live)
    print("SHAP verified", len(completed), "complete repeats", len(completed) // SETTINGS, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replicates", type=int, choices=range(1, REPS + 1))
    cli.add_argument("--minutes", type=int, default=0, help="Omit for a read-only check")
    args = cli.parse_args()
    extend(args.replicates, args.minutes)
