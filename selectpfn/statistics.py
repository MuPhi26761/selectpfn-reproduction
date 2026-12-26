"""Statistical methods used in the paper. All resampling operates on complete datasets."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from .comparability import paired_equal
from .data import seed
from .exact import gp_regret


def bootstrap(values, key, draws=2000, geo=False):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (geo and min(a) <= 0):
        raise ValueError(f"Invalid sample for {key}")
    if geo:
        a = np.log(a)
    out = {"estimate": float(a.mean())}
    if draws > 0 and len(a) > 1:
        rng = np.random.default_rng(seed("bootstrap", key))
        chunk = max(1, 1_000_000 // len(a))
        sample = np.empty(draws)
        for start in range(0, draws, chunk):
            block = sample[start : start + chunk]
            idx = rng.integers(len(a), size=(len(block), len(a)), dtype=np.int32)
            block[:] = a[idx].mean(1)
        out["lo"], out["hi"] = np.quantile(sample, [0.025, 0.975]).tolist()
    if geo:
        return {k: math.exp(v) for k, v in out.items()}
    return out


def signed(d):
    d = np.array(d)
    if not np.any(d):
        return 1.0
    return float(
        wilcoxon(
            d,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="approx" if len(d) > 50 else "auto",
        ).pvalue
    )


def holm(values):
    keys = sorted(values, key=values.get)
    running = 0.0
    ans = {}
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - i) * values[k]))
        ans[k] = running
    return ans


def paired(a, b):
    if len(a) > len(b):
        ix = {r["key"]: r for r in b}
        pairs = ((r, ix[r["key"]]) for r in a if r["key"] in ix)
    else:
        ix = {r["key"]: r for r in a}
        pairs = ((ix[r["key"]], r) for r in b if r["key"] in ix)
    for x, y in pairs:
        if not paired_equal(x["key"], x.get("fingerprint"), y.get("fingerprint")):
            raise ValueError(
                f"Dataset mismatch in paired analysis of {x.get('method')} and {y.get('method')}: {x['key']}"
            )
        if (
            x.get("test_fingerprint")
            and y.get("test_fingerprint")
            and not paired_equal(x["key"], x["test_fingerprint"], y["test_fingerprint"], test=True)
        ):
            raise ValueError(f"Test rows differ for {x['key']}")
        yield x, y


def equal_mass(q, active, bins=10):
    q = np.asarray(q)
    active = np.asarray(active)
    if q.shape != active.shape or q.ndim != 1 or not len(q):
        raise ValueError("Invalid variable pairs")
    order = np.argsort(q, kind="stable")
    gap = active[order] - q[order]
    parts = np.array_split(gap, min(bins, len(q)))
    d = [abs(float(np.mean(a))) for a in parts]
    return dict(ece=float(np.average(d, weights=[len(a) for a in parts])), deviation=max(d))


def reliability(q, active):
    """Fixed-width bins with the symmetric 1.96 s.e. bars recovered from Figure 4."""
    q = np.asarray(q)
    active = np.asarray(active)
    group = np.clip((q * 10).astype(int), 0, 9)
    series = []
    for j in range(10):
        ids = group == j
        n = int(ids.sum())
        if not n:
            continue
        mu = float(q[ids].mean())
        p = float(active[ids].mean())
        half = 1.96 * math.sqrt(p * (1 - p) / n)
        series.append(dict(bin=j, n=n, x=mu, y=p - mu, lo=p - half - mu, hi=p + half - mu))
    return series


def strata(row):
    n, p = row["n"], row["p"]
    s = len(row["active"])
    z = row["snr"]
    return (
        "dependence=" + row["dep"],
        "n=" + ("<100" if n < 100 else "100-299" if n < 300 else ">=300"),
        "p=" + ("5-20" if p <= 20 else "21-100" if p <= 100 else "101-500"),
        "SNR=" + ("null" if s == 0 else "<1" if z < 1 else "1-5" if z < 5 else ">=5"),
        "family=" + row["family"],
        "|S|" + ("=0" if s == 0 else "=1-3" if s <= 3 else "=4-10" if s <= 10 else ">=10"),
    )


def calibration(rows, bins=10):
    from sklearn.metrics import average_precision_score

    # Allocate global arrays once. Each selection is a vector over tasks before repetition.
    lengths = np.array([r["p"] for r in rows])
    pos = np.cumsum(lengths) - lengths
    q = np.concatenate([np.asarray(r["q"]) for r in rows])
    active = np.zeros(len(q), bool)
    ids = defaultdict(list)
    for i, r in enumerate(rows):
        if len(r["q"]) != r["p"]:
            raise ValueError("Wrong number of probabilities")
        active[pos[i] + np.array(r["active"], int)] = True
        for label in strata(r):
            ids[label].append(i)
    summary = equal_mass(q, active, bins)
    summary.update(pairs=len(q), auprc=float(average_precision_score(active, q)) if active.any() else 0.0)
    groups = {}
    ok = obs = 0
    for label, idx in sorted(ids.items()):
        mask = np.zeros(len(lengths), bool)
        mask[idx] = True
        keep = np.repeat(mask, lengths)
        res = equal_mass(q[keep], active[keep], bins)
        res.update(pairs=int(keep.sum()))
        groups[label] = res
        if label.startswith(("n=", "p=", "dependence=")):
            obs += 1
            ok += int(res["deviation"] <= 0.05)
    summary.update(within=ok, observable=obs)
    return dict(summary=summary, groups=groups, reliability=reliability(q, active))


def gp_comparison(reference, other, method):
    by_id = {r["key"]: r for r in reference}
    if len(by_id) != len(reference) or len({r["key"] for r in other}) != len(other):
        raise ValueError("Repeated GP task identifier")
    values = defaultdict(list)
    details = defaultdict(list)
    per_size = defaultdict(list)
    for row in other:
        if row["key"] not in by_id:
            continue
        truth = by_id[row["key"]]
        for field in ("rep", "active", "n", "p"):
            if field in truth and field in row and truth[field] != row[field]:
                raise ValueError(f"Unpaired GP task {row['key']} ({field})")
        pi = np.asarray(truth["pip"])
        mask = pi > 0.5
        pred = np.asarray(row["mask"], bool)
        if pi.shape != pred.shape:
            raise ValueError("Unpaired task dimension")
        match = float(np.array_equal(mask, pred))
        values["agreement"].append(match)
        per_size[len(truth["active"])].append(match)
        if np.all(abs(pi - 0.5) >= 0.1):
            values["unambiguous"].append(match)
        if len(truth["log_pred"]) != len(row["log_pred"]):
            raise ValueError("Unpaired query rows")
        values["nll_gap"].append(float(np.mean(np.asarray(truth["log_pred"]) - row["log_pred"])))
        if row.get("pip") is None:
            continue
        q = np.asarray(row["pip"])
        if q.shape != pi.shape or not np.isfinite(q).all() or not np.array_equal(q > 0.5, pred):
            raise ValueError("MPM inconsistent with PIP")
        errors = gp_regret(pi, q)
        values["mae"].append(float(errors["mae"].mean()))
        for k, a in errors.items():
            details[k].append(a)
        if method.startswith("gp"):
            rng = np.random.default_rng(seed("randomized", method, row["key"]))
            err = rng.permutation(errors["mae"]) * rng.choice([-1.0, 1.0], size=len(q))
            values["randomized"].append(float(np.array_equal(mask, pi + err > 0.5)))
    extra = {}
    if details:
        a = {k: np.concatenate(v) for k, v in details.items()}
        extra = {k: float(v.mean()) for k, v in a.items() if np.isfinite(v).all()}
        extra["near_share"] = float(a["near"][a["disagree"]].mean()) if a["disagree"].any() else None
        extra["margin_on_disagreement"] = (
            float(a["margin"][a["disagree"]].mean()) if a["disagree"].any() else None
        )
        extra["misclassification_bound_holds"] = bool(
            (a["margin"][a["disagree"]] <= a["mae"][a["disagree"]] + 1.0e-12).all()
        )
        if "kl" in extra:
            extra["sqrt_twice_kl"] = float(np.sqrt(2.0 * extra["kl"]))
        extra["variables"] = len(a["mae"])
        if np.max(a["regret"] - a["refined"]) > 1.0e-10:
            raise AssertionError("Regret exceeds pointwise bound")
    extra["agreement_by_size"] = {str(k): float(np.mean(v)) for k, v in per_size.items()}
    return values, extra
