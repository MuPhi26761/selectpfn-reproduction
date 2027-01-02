"""Reproduce the discrepancy diagnostics on CPU from public tables and sufficient statistics.

These are post-hoc explanations. Never feed an alternate generator, metric or
threshold back into the primary comparison. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import qmc, spearmanr

from scripts.gap_extract import ARCHIVE_HASH, DEST, EXTRA_HASH, digest, require
from selectpfn import data

PANELS = Path("output/verification/panels")
BASE = DEST.parent
REPORT = Path("output/report/comparison.csv")
SEED = 261021950
STUDIES = {"main": (1, 7200), "low": (3, 2400), "known": (12, 1400), "prototype": (1, 7200)}


def read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)


def checked_inputs():
    manifest = json.loads((DEST / "manifest.json").read_text())
    require(
        manifest["archive_sha256"] == ARCHIVE_HASH
        and manifest["additional_omega_01_0_sha256"] == EXTRA_HASH,
        "Measurement source changed",
    )
    files = ("generator_hits", "rank_blocks", "sweep_cases", "calibration_scores", "gp_tasks")
    for f in files:
        require(
            digest(DEST / (f + ".csv")) == manifest["tables"][f + ".csv"], "Unexpected evidence for " + f
        )
    return {f: read(DEST / (f + ".csv")) for f in files}


def one(frame, **selectors):
    for col, val in selectors.items():
        frame = frame.loc[frame[col].eq(val)]
    require(len(frame) == 1, f"Expected a single match for {selectors}, found {len(frame)}")
    return frame.iloc[0]


def rank_areas(blocks, columns):
    """Integrate the PR staircase with either right endpoints or trapezoids.

    Each block has (number ranked higher, number tied, positives among ties).
    Negative-only steps have zero recall width. Precision at zero predictions
    is one, as in the final endpoint of sklearn's precision_recall_curve.
    """
    hits = last = 0
    mass = linear = 0.0
    for before, tied, positive in blocks:
        require(last <= before and 0 < positive <= tied and before + tied <= columns, "Invalid rank block")
        previous = hits / before if before else 1.0
        hits += positive
        last = before + tied
        precision = hits / last
        mass += positive * precision
        linear += positive * (precision + previous) / 2
    require(0 < hits < columns, "Invalid rank support")
    return mass / hits, linear / hits, hits


def integration(frame, report):
    require(not frame.duplicated(["study", "key"]).any(), "Repeated ranking case")
    require(set(frame.study) == set(STUDIES), "Unknown or missing ranking study")
    expanded = read("output/extended/comparison.csv")
    raw = []
    for r in frame.itertuples():
        blocks = [tuple(map(int, x.split("/"))) for x in r.positive_blocks.split()]
        ap, trap, count = rank_areas(blocks, r.columns)
        source, design, *_ = r.key.split("/")
        require(
            count == data.SIZES[design]
            and 0 <= r.true_selected <= min(count, r.selected)
            and r.selected <= r.columns,
            "Wrong number of active or selected features",
        )
        raw.append(
            dict(
                study=r.study,
                design=design,
                source=source,
                key=r.key,
                ap=ap,
                trapezoid=trap,
                exact=int(r.true_selected == r.selected == count),
                empty=r.selected == 0,
                perfect=(ap == 1),
                missed_only=(r.true_selected < count and r.true_selected == r.selected),
                added_only=(r.true_selected == count and r.selected > count),
                mixed=(r.true_selected < count and r.selected > r.true_selected),
                tpr=r.true_selected / count,
                fdp=(r.selected - r.true_selected) / max(1, r.selected),
            )
        )
    all_cases = pd.DataFrame(raw)
    out = []
    for study, (table, n) in STUDIES.items():
        ledger = expanded if study == "prototype" else report
        subset = all_cases.loc[all_cases.study == study]
        require(
            len(subset) == n
            and set(subset.key) == {c.key for c in data.grid("main" if study == "prototype" else study)},
            "Wrong rank grid",
        )
        row = one(ledger, table=table, row="main-0", metric="auprc", statistic="estimate")
        ref = float(row.published)
        for group in ("ABCD", "ABC", *"ABCD"):
            z = subset.loc[subset.design.isin(list(group))]
            require(len(z) == n * len(group) // 4, "Unequal design weights")
            a, b = z.ap.mean(), z.trapezoid.mean()
            if group == "ABCD":
                require(abs(a - float(row.measured)) < 1e-12, "AP reconstruction changed")
                for metric in ("fdp", "exact", "tpr"):
                    if metric == "exact" and table != 1 or metric == "tpr" and table == 12:
                        continue
                    target = float(
                        one(ledger, table=table, row="main-0", metric=metric, statistic="estimate").measured
                    )
                    require(abs(z[metric].mean() - target) < 1e-12, f"Wrong {metric}")
            out.append(
                dict(
                    study=study,
                    designs=group,
                    cases=len(z),
                    ap=a,
                    trapezoid=b,
                    change=b - a,
                    ap_minus_paper=a - ref if group == "ABCD" else None,
                    trapezoid_minus_paper=b - ref if group == "ABCD" else None,
                    tpr=z.tpr.mean(),
                    fdp=z.fdp.mean(),
                    exact=z.exact.mean(),
                    exact_cases=z.exact.sum(),
                    empty=z["empty"].sum(),
                    perfect_rank=z.perfect.sum(),
                    missed_only=z.missed_only.sum(),
                    added_only=z.added_only.sum(),
                    mixed=z.mixed.sum(),
                    perfect_with_omissions=(z.perfect & z.missed_only).sum(),
                    perfect_with_additions=(z.perfect & z.added_only).sum(),
                )
            )
    return pd.DataFrame(out)


def contributions(areas):
    out = []
    for s, filename in (("main", "design_contributions.csv"), ("low", "low_design_contributions.csv")):
        d = read(PANELS.parent / filename)
        total = one(d, method="main-0", designs="ABCD")
        require(0 < total.change_min < total.change_max, "Invalid denominator for contribution share")
        for group in ("ABCD", "ABC", "A", "B", "C", "D"):
            r = one(d, method="main-0", designs=group)
            if group == "C" and s == "main":
                # Table 5 has an extra decimal on C. Use the tighter accounting in main_designs.
                r = one(read(PANELS / "main_designs.csv"), step=80000, designs="C")
                low, high = r.paper_min, r.paper_max
            else:
                low, high = r.source_min, r.source_max
            point = one(areas, study=s, designs=group).ap
            w = len(group) / 4
            require(abs(point - r.measured) < 1e-12, "Inconsistent AP aggregate")
            lo, hi = w * (point - high), w * (point - low)
            require(
                abs(lo - r.contribution_min) < 1e-12 and abs(hi - r.contribution_max) < 1e-12,
                "Inconsistent rounding envelope",
            )
            # Conservative outer bounds only. Correlated extrema need not be jointly attainable.
            shares = [a / b for a in (lo, hi) for b in (total.change_min, total.change_max)]
            out.append(
                dict(
                    study=s,
                    designs=group,
                    n=r.cases,
                    reproduced=point,
                    paper_lo=low,
                    paper_hi=high,
                    contribution_lo=lo,
                    contribution_hi=hi,
                    share_lo=min(shares) if group != "ABCD" else 1.0,
                    share_hi=max(shares) if group != "ABCD" else 1.0,
                )
            )
    return pd.DataFrame(out)


def weighted_ap(frame, weights):
    """Pair-weighted pooled average precision, preserving ties across strata."""
    w = np.asarray(weights, float)
    require(w.shape == (len(frame),) and np.all(w > 0) and np.isfinite(w).all(), "Bad pair weights")
    active = frame.active.to_numpy()
    count = frame["count"].to_numpy()
    require(np.all((0 <= active) & (active <= count)) and active.sum() > 0, "Invalid positives")
    temp = pd.DataFrame(dict(score=frame.score.to_numpy(), yes=w * active, total=w * count))
    ties = temp.groupby("score")[["yes", "total"]].sum().sort_index(ascending=False)
    positives = ties.yes.sum()
    return float((ties.yes * ties.yes.cumsum() / ties.total.cumsum()).sum() / positives), positives / float(
        ties.total.sum()
    )


def mix_check(frame):
    published = read("reference/targets.csv")
    targets = (
        published.loc[(published.table == 17) & (published.metric == "pairs")]
        .set_index("row")
        .published.astype(int)
    )
    public = read(PANELS / "final_calibration_strata.csv").set_index("group")
    original = json.loads((PANELS.parent / "final_calibration.json").read_text())["summary"]
    rows = []
    for name in ("p", "n", "dependence"):
        data_set = frame[frame.stratum.str.startswith(name + "=")].copy()
        counts = data_set.groupby("stratum")["count"].sum()
        require(
            counts.sum() == original["pairs"]
            and data_set.active.sum() == original["positives"]
            and (counts == public.loc[counts.index, "pairs"]).all()
            and targets.loc[counts.index].sum() == 1060307,
            "Stratum totals changed",
        )
        before, prevalence = weighted_ap(data_set, np.ones(len(data_set)))
        require(abs(before - original["auprc"]) < 1e-12, "Incorrect pooled AP")
        if not rows:
            rows.append(dict(group="as_observed", ap=before, active_share=prevalence, change=0))
        weights = data_set.stratum.map(targets.loc[counts.index] / counts).to_numpy()
        after, rate = weighted_ap(data_set, weights)
        rows.append(dict(group=name, ap=after, active_share=rate, change=after - before))
    # A separate counterfactual changes only the base rate. It does not assign
    # a causal effect to prevalence and is never applied to the primary scores.
    pub = read("reference/figure4_recovery.csv")
    pub = pub.loc[pub.model == "main-0"]
    d = data_set.groupby("score", as_index=False)[["active", "count"]].sum()
    yes = d.loc[d.active > 0].copy()
    yes["count"] = yes.active
    no = d.loc[d["count"] > d.active].copy()
    no["count"] -= no.active
    no["active"] = 0
    weights = np.r_[
        np.full(len(yes), pub.active.sum() / yes.active.sum()),
        np.full(len(no), (pub.n.sum() - pub.active.sum()) / no["count"].sum()),
    ]
    after, rate = weighted_ap(pd.concat([yes, no], ignore_index=True), weights)
    rows.append(dict(group="active_share_only", ap=after, active_share=rate, change=after - before))
    return pd.DataFrame(rows)


def sweep(frame):
    require(set(frame.model) == {"omega-00-0", "omega-01-0", "omega-30-0", "main-0"}, "Incomplete sweep")
    require(
        (frame.hits + frame.missed_inside + frame.missed_boundary + frame.missed_outside == 2).all()
        and (frame.top6_min <= frame.top6_max).all()
        and (frame.top6_max <= 2).all()
        and frame.ties.sum() == 0,
        "Inconsistent detection counts",
    )
    out = []
    for model, z in frame.groupby("model"):
        require(
            set(zip(z.n, z.snr, z.rep)) == {(c.n, c.snr, c.rep) for c in data.grid("sweep")}
            and len(z) == 3000,
            "Expected complete paired sweep",
        )
        groups = [((0, 0), z), *z.groupby(["n", "snr"])]
        for (n, snr), w in groups:
            hits = int(w.hits.sum())
            out.append(
                dict(
                    model=model,
                    step=80000 if model == "main-0" else 40000,
                    n=n,
                    snr=snr,
                    cases=len(w),
                    auprc=w.auprc.mean(),
                    targets=2 * len(w),
                    detected=hits,
                    rate=hits / (2 * len(w)),
                    both=int((w.hits == 2).sum()),
                    neither=int((w.hits == 0).sum()),
                    mean_q34=w.pair_sum.sum() / (2 * len(w)),
                    top6_min=w.top6_min.sum(),
                    top6_max=w.top6_max.sum(),
                    missed_inside=w.missed_inside.sum(),
                    missed_boundary=w.missed_boundary.sum(),
                    missed_outside=w.missed_outside.sum(),
                    null_rate=w.false_positives.sum() / (44 * len(w)),
                )
            )
    out = pd.DataFrame(out)
    # The archived endpoint contrast is a paired estimate. Variables in a pair
    # are not independent replicates.
    pair = one(read("output/omega-compact/omega_contrasts.csv"), metric="auprc")
    delta = one(out, model="omega-30-0", n=0).auprc - one(out, model="omega-00-0", n=0).auprc
    require(abs(pair.estimate - delta) < 1e-12, "Endpoint contrast changed")
    return out


def gp_check(frame):
    require(
        len(frame) == 2000
        and frame.task.nunique() == 2000
        and frame.p.sum() == 17966
        and (frame.missed <= frame.oracle).all()
        and (frame.added <= frame.p - frame.oracle).all(),
        "Invalid GP grid",
    )
    rows = []
    for group, z in (("all", frame), ("near", frame[frame.near > 0]), ("clear", frame[frame.near == 0])):
        wrong = z.missed + z.added
        rows.append(
            dict(
                group=group,
                tasks=len(z),
                variables=z.p.sum(),
                near=z.near.sum(),
                variable_errors=wrong.sum(),
                near_errors=z.near_errors.sum(),
                correct_tasks=(wrong == 0).sum(),
                agreement=(wrong == 0).mean(),
                error_rate=wrong.sum() / z.p.sum(),
                mae=z.mae.mean(),
                omissions_only=((z.missed > 0) & (z.added == 0)).sum(),
                additions_only=((z.added > 0) & (z.missed == 0)).sum(),
                mixed=((z.added > 0) & (z.missed > 0)).sum(),
            )
        )
    saved = one(read(PANELS / "gp_schedules.csv"), profile="compact", method="gp-25k", task_count=2000)
    require(
        abs(rows[0]["mae"] - saved.mae) < 1e-12
        and rows[0]["agreement"] == saved.agreement
        and abs(rows[-1]["agreement"] - saved.unambiguous) < 1e-12,
        "GP disagreement",
    )
    return pd.DataFrame(rows)


def design_probe(draw, scramble, power=15):
    """Probe each published-law reconstruction on common independent normal inputs.

    This post-hoc diagnostic uses neither a learned predictor nor any data from
    the article. Its squared correlations describe individual linear signals,
    not a variable's total causal contribution. The swap score additionally
    captures non-linear and interacting effects at rho=0.
    """
    probe = ndtri(qmc.Sobol(d=16, seed=scramble, scramble=True).random_base2(power))
    x, copy = np.hsplit(probe, 2)
    with patch.object(data, "D_WEIGHTS", data._d_weights(draw)):
        signal = data.signal("D", x)
        marginal = np.corrcoef(np.column_stack((x, signal)), rowvar=False)[-1, :8] ** 2
        total = []
        for j in range(8):
            other = x.copy()
            other[:, j] = copy[:, j]
            total.append(np.mean((signal - data.signal("D", other)) ** 2) / (2 * signal.var()))
    return np.array([marginal, total])


def generator_probe(hits):
    require(
        set(hits.seed) == set(range(65))
        and len(hits) == 585
        and not hits.duplicated(["seed", "n", "rho"]).any()
        and (hits.cases == 12).all()
        and set(hits.n) == {100, 300, 800}
        and set(hits.rho) == {0.0, 0.5, 0.8},
        "Incomplete generator grid",
    )
    cols = [f"x{i}" for i in range(1, 9)]
    require(((hits[cols] >= 0) & (hits[cols] <= 12)).all(axis=None), "Impossible hit count")
    marginal_rows = []
    # Fresh scrambles used after a 2**14 exploratory check (seed 4150).
    for seed in range(65):
        values = np.stack([design_probe(seed, s) for s in (4151, 4152)])
        means = values.mean(axis=0)
        z = hits[hits.seed == seed].set_index(["n", "rho"])
        for j, col in enumerate(cols):
            marginal_rows.append(
                dict(
                    seed=seed,
                    position=j + 1,
                    r2_1=values[0, 0, j],
                    r2_2=values[1, 0, j],
                    r2=means[0, j],
                    total=means[1, j],
                    hits_main=int(z.loc[[100, 300], col].sum()),
                    hits_main_independent=int(z.loc[[(100, 0.0), (300, 0.0)], col].sum()),
                    hits_800=int(z.loc[800, col].sum()),
                    hits_800_independent=int(z.at[(800, 0.0), col]),
                )
            )
    inputs = pd.DataFrame(marginal_rows)
    d_ap = read(PANELS / "design_D_by_weight.csv").query("step==80000 and study=='main'").set_index("seed")
    d_rec = read(PANELS / "design_D_recovery.csv").query("n==800").set_index("seed")
    d_ols = read(PANELS / "design_D_65.csv").query("n==800").set_index("fixed_seed")
    require(
        (d_ap.cases == 72).all() and (d_rec.cases == 36).all() and (d_ols.cases == 540).all(),
        "Invalid generator sensitivity panel sizes",
    )
    records = []
    for seed, block in inputs.groupby("seed"):
        # Different predictor positions within a network are not independent.
        order = block.sort_values("r2")
        row = dict(
            seed=seed,
            min_r2=block.r2.min(),
            min_r2_1=block.r2_1.min(),
            min_r2_2=block.r2_2.min(),
            least_visible=int(order.iloc[0].position),
            min_total=block.total.min(),
            weak_inputs=int((block.r2 < 0.01).sum()),
            weakest_two_hits=int(order.head(2).hits_main.sum()),
            strongest_two_hits=int(order.tail(2).hits_main.sum()),
            weakest_two_rho0=int(order.head(2).hits_main_independent.sum()),
            strongest_two_rho0=int(order.tail(2).hits_main_independent.sum()),
            auprc=d_ap.at[seed, "auprc"],
            exact_800=d_rec.at[seed, "rate"],
            ols_800=d_ols.at[seed, "geometric_mean_rmse_over_noise"],
        )
        records.append(row)
    outputs = pd.DataFrame(records)
    other = outputs[outputs.seed != 0]
    corr = []
    for metric in ("min_r2", "min_r2_1", "min_r2_2", "min_total", "weak_inputs", "ols_800"):
        raw = other[metric].to_numpy()
        original = outputs.iloc[0][metric]
        corr.append(
            dict(
                metric=metric,
                original=original,
                alternative_median=np.median(raw),
                higher=int((raw > original).sum()),
                equal=int((raw == original).sum()),
                spearman_ap=spearmanr(raw, other.auprc).statistic,
                spearman_exact_800=spearmanr(raw, other.exact_800).statistic,
            )
        )
    return inputs, outputs, pd.DataFrame(corr)


def training_grid():
    """Separate the within-reconstruction contrast from the cross-paper gap."""
    ref = read(PANELS / "full_main_grid.csv")
    mask = ref.metric.eq("auprc")
    a = ref.loc[mask].pivot(index="method", columns="group", values="full")
    require(np.max(np.abs(a[list("ABCD")].mean(axis=1) - a["all"])) < 1e-12, "Invalid Table 1 weighting")
    a["ABC"] = a[list("ABC")].mean(axis=1)
    reduced = a.loc["main-0"]
    final = a.loc["paper-80000"]
    rows = []
    for tag in ("all", "ABC", *"ABCD"):
        fraction = {"all": 1, "ABC": 0.75}.get(tag, 0.25)
        diff = final[tag] - reduced[tag]
        rows.append(
            dict(
                group=tag,
                cases=int(7200 * fraction),
                prototype=reduced[tag],
                standard=final[tag],
                gain=diff,
                contribution=fraction * diff,
                share=fraction * diff / (final["all"] - reduced["all"]),
            )
        )
    controls = []
    for r in read(PANELS / "standard_pairs.csv").query("table==15").itertuples():
        control = a.loc[r.reference]
        require(abs(final["all"] - control["all"] - r.estimate) < 1e-12, "Incorrect baseline")
        controls.append(
            dict(
                method=r.reference,
                all_advantage=r.estimate,
                abc_advantage=final.ABC - control.ABC,
                d_advantage=final.D - control.D,
                prototype_abc_advantage=reduced.ABC - control.ABC,
            )
        )
    require(len(controls) == 12, "Missing controls")
    return pd.DataFrame(rows), pd.DataFrame(controls)


def real_response():
    frame = read(PANELS / "response_pairs.csv")
    rows = []
    for (model, step), z in frame.groupby(["model", "step"]):
        total = one(z, source="all")
        sources = z[z.source != "all"]
        require(sources.cases.sum() == total.cases == 350 and len(sources) == 4, "OpenML split counts")
        mean_log = (np.log(sources.estimate) * sources.cases).sum() / total.cases
        require(abs(np.exp(mean_log) - total.estimate) < 1e-12, "Different geometric mean")
        for r in sources.itertuples():
            contribution = np.log(r.estimate) * r.cases / total.cases
            rows.append(
                dict(
                    model=model,
                    step=step,
                    source=r.source,
                    cases=r.cases,
                    estimate=r.estimate,
                    all_sources=total.estimate,
                    log_contribution=contribution,
                    log_share=contribution / mean_log,
                    without_source=np.exp(
                        (mean_log - contribution) * total.cases / (total.cases - r.cases)
                    ),
                )
            )
    return pd.DataFrame(rows)


def response_strength(draws):
    """Treat the generator as the unit, keeping its 72 cases and 8 inputs together."""
    require(set(draws.seed) == set(range(65)) and len(draws) == 65, "Wrong generator list")
    z = draws[draws.seed != 0].sort_values("seed")
    rows = []
    for group, n, suffix in (("all", 72, "hits"), ("independent", 24, "rho0")):
        w = z["weakest_two_" + suffix].to_numpy() / (2 * n)
        s = z["strongest_two_" + suffix].to_numpy() / (2 * n)
        require(((0 <= w) & (w <= 1) & (0 <= s) & (s <= 1)).all(), "Invalid selection fraction")
        boot = np.random.default_rng(SEED).integers(0, 64, size=(2000, 64))
        lo, hi = np.quantile((s - w)[boot].mean(axis=1), [0.025, 0.975])
        rows.append(
            dict(
                group=group,
                draws=64,
                cases_per_draw=n,
                weakest=w.mean(),
                strongest=s.mean(),
                difference=(s - w).mean(),
                lo=lo,
                hi=hi,
                higher=int((s > w).sum()),
                ties=int((s == w).sum()),
            )
        )
    return pd.DataFrame(rows)


def support_errors(report):
    """Use only the 30-repeat Table 18 cells. Never impute Table 1 subgroup results."""
    # Rounded fractions of counts constrain the population of published means.
    rows = []
    for metric in ("exact", "fnr", "fpr"):
        for n in (100, 300, 800):
            for design in ("A", "B", "C", "D", "L", "L10"):
                key = f"{design}-{n}"
                r = one(report, table=18, row=key, metric="main-0_" + metric, statistic="estimate")
                require(r.coverage == "complete" and int(r.available) == 540, "Incomplete support cell")
                measured = float(r.measured)
                printed = float(r.published)
                eps = 0.5 * 10 ** (-len(r.published.split(".")[1]))
                lo, hi = max(0, printed - eps), min(1, printed + eps)
                if metric in ("exact", "fnr"):
                    trials = 540 * (1 if metric == "exact" else data.SIZES[design])
                    lo = np.ceil(trials * lo - 1e-10) / trials
                    hi = np.floor(trials * hi + 1e-10) / trials
                    require(lo <= hi, "Inconsistent rounding bin")
                rows.append(
                    dict(
                        design=design,
                        n=n,
                        metric=metric,
                        cases=540,
                        reproduced=measured,
                        paper=printed,
                        difference=measured - printed,
                        difference_lo=measured - hi,
                        difference_hi=measured - lo,
                    )
                )
    df = pd.DataFrame(rows)
    totals = []
    for metric in ("exact", "fnr", "fpr"):
        for sizes in ((100, 300), (800,)):
            for group in ("ABCD", "ABC", "D"):
                z = df[(df.metric == metric) & df.design.isin(list(group)) & df.n.isin(sizes)]
                contribution = len(group) / 4
                totals.append(
                    dict(
                        metric=metric,
                        sizes="+".join(map(str, sizes)),
                        designs=group,
                        cases=z.cases.sum(),
                        measured=z.reproduced.mean(),
                        paper_rounded_mean=z.paper.mean(),
                        gap=z.difference.mean(),
                        gap_lo=z.difference_lo.mean(),
                        gap_hi=z.difference_hi.mean(),
                        contribution=z.difference.mean() * contribution,
                        contribution_lo=z.difference_lo.mean() * contribution,
                        contribution_hi=z.difference_hi.mean() * contribution,
                    )
                )
    return df, pd.DataFrame(totals)


def error_components(report):
    """How much of a Table 19 log gap remains when the true support is given?"""
    estimates = report[report.table.eq(19) & report.metric.eq("main-0_bma")]
    require(len(estimates) == 18, "Incomplete noise-floor grid")
    rows = []
    for r in estimates.itertuples():
        oracle = one(report, table=19, row=r.row, metric="main-0_oracle", statistic="estimate")
        ols = one(report, table=19, row=r.row, metric="ols", statistic="estimate")
        design, n = r.row.split("-")
        overall = float(r.measured) / float(r.published)
        given = float(oracle.measured) / float(oracle.published)
        rows.append(
            dict(
                design=design,
                n=int(n),
                cases=int(r.available),
                bma=float(r.measured),
                paper_bma=float(r.published),
                ratio_bma=overall,
                given_support=float(oracle.measured),
                paper_given_support=float(oracle.published),
                ratio_given=given,
                ratio_extra=overall / given,
                ols=float(ols.measured),
                paper_ols=float(ols.published),
                difference_ols=float(ols.measured) - float(ols.published),
            )
        )
    return pd.DataFrame(rows)


def knockoffs():
    rows = []
    for filename in (
        Path("output/extended/knockoff_selection_counts.csv"),
        PANELS.parent / "knockoff_counts.csv",
    ):
        source = read(filename)
        for r in source.itertuples():
            require(
                0 < r.nonempty <= r.n == r.expected
                and abs(r.mean_fdp_conditional * r.fraction_nonempty - r.fdr) < 1e-10,
                "Knockoff identity",
            )
            require(r.power <= r.fraction_nonempty, "Power cannot exceed discovery frequency")
            rows.append(
                dict(
                    method=r.method,
                    group=r.group,
                    construction=r.construction,
                    nominal=r.nominal,
                    cases=r.n,
                    discoveries_in=r.nonempty,
                    frequency=r.fraction_nonempty,
                    conditional_power=r.power / r.fraction_nonempty,
                    power=r.power,
                    conditional_fdp=r.mean_fdp_conditional,
                    fdr=r.fdr,
                )
            )
    return pd.DataFrame(rows)


def coverage():
    groups = read(PANELS.parent / "metric_groups.csv")
    standard = read(PANELS.parent / "standard_scope.csv")
    keys = ["table", "row", "metric"]
    require(not groups.duplicated(keys).any() and not standard.duplicated(keys).any(), "Duplicate metric")
    joined = standard.merge(groups, on=keys, validate="1:1", how="left")
    require(
        (joined.result_complete == joined.complete).all()
        and (joined.matches_at_print_precision == joined.all_match).all(),
        "Coverage conflict",
    )
    results = []
    for t in range(1, 21):
        first = groups[groups.table == t]
        second = joined[joined.table == t]
        results.append(
            dict(
                table=t,
                all_entries=len(first),
                complete=first.complete.sum(),
                matched=first.all_match.sum(),
                standard_entries=len(second),
                standard_complete=second.complete.sum(),
                standard_matching=second.all_match.sum(),
                standard_matching_p=(second.all_match & second.metric.isin(["p", "holm"])).sum(),
            )
        )
    return pd.DataFrame(results)


def run(out=BASE):
    data_sets = checked_inputs()
    report = read(REPORT)
    rank = integration(data_sets["rank_blocks"], report)
    gains, controls = training_grid()
    inputs, draws, associations = generator_probe(data_sets["generator_hits"])
    support, support_groups = support_errors(report)
    tables = {
        "support": support,
        "support_groups": support_groups,
        "prediction": error_components(report),
        "knockoffs": knockoffs(),
        "coverage": coverage(),
        "visibility": response_strength(draws),
        "integration": rank,
        "localization": contributions(rank),
        "training": gains,
        "controls": controls,
        "generator_features": inputs,
        "generator_summary": draws,
        "generator_associations": associations,
        "gp_errors": gp_check(data_sets["gp_tasks"]),
        "calibration": mix_check(data_sets["calibration_scores"]),
        "interactions": sweep(data_sets["sweep_cases"]),
        "real_prediction": real_response(),
    }
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    saved = run(args.out)
    for key, df in saved.items():
        print(f"{key}  {len(df)} rows")
