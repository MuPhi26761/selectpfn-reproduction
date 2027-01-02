import pytest

from scripts.bilan import (
    calibration_row,
    extension_guide,
    final_change,
    low_report,
    real_data,
    standard_findings,
)


def test_summary_uses_longest_eligible_common_grid_without_adding_the_first_replicate():
    from scripts.bilan import latest_prediction

    before = dict(measured="0.92", expected="7200", available="144")
    one = dict(model="main-0", step="80000", replicates="1", cases="144", bma_tab="0.92")
    five = dict(one, replicates="5", cases="720", bma_tab="0.95")
    other = dict(one, step="4000", cases="1440", replicates="10", bma_tab="1.25")
    result = latest_prediction("9", [other, five, one], before)
    assert result == dict(before, measured="0.95", available="720")
    assert before["available"] == "144"
    with pytest.raises(ValueError, match="disagree"):
        latest_prediction("9", [dict(one, bma_tab="1.0")], before)
    with pytest.raises(ValueError, match="grid"):
        latest_prediction("9", [dict(five, cases="719")], before)
    with pytest.raises(ValueError, match="grid"):
        latest_prediction("9", [one, five, five], before)
    initial = dict(measured="1.1", expected="540", available="18")
    cells = [
        dict(one, group="C-800", cases="18", bma="1.1"),
        dict(one, group="all", cases="324", bma="1.6"),
        dict(five, group="C-800", cases="90", bma="1.12"),
    ]
    assert latest_prediction("19", cells, initial) == dict(initial, available="90", measured="1.12")


def test_final_summary_separates_partial_tests_and_counts_probability_matches():
    jobs = [
        dict(
            study=name,
            method="main-0",
            observed_step="80000",
            records=str(size),
            expected=str(size),
            status="complete",
        )
        for name, size in [
            ("main", 7200),
            ("low", 2400),
            ("sweep", 3000),
            ("known", 1400),
            ("response", 350),
            ("calibration", 10000),
            ("prediction", 7200),
            ("support", 9720),
            ("support_predict", 9720),
        ]
    ]
    standard = [
        dict(metric=metric, result_complete=True, matches_at_print_precision=metric != "exact")
        for metric in ("p", "exact", "auprc")
    ]
    rows = []
    for t, metrics in [
        (1, "auprc exact fdp"),
        (3, "auprc"),
        (6, "t50_34"),
        (12, "auprc"),
        (13, "tab_ratio"),
        (8, "ece"),
        (9, "bma_tab"),
        (11, "exact_C800"),
        (19, "main-0_bma"),
    ]:
        for metric in metrics.split():
            rows.append(
                dict(
                    table=str(t),
                    row="C-800" if t == 19 else "main-0",
                    metric=metric,
                    kind="performance",
                    statistic="estimate",
                    measured="0.5",
                    published="0.5",
                    expected="7200",
                    available="144" if t == 9 else "7200",
                    reduced="False",
                    status="partial" if t == 9 else "match",
                )
            )
    text = "\n".join(standard_findings(rows, jobs, standard))
    assert "9 of 9 complete series" in text
    assert "144 / 7,200 | 0.5000 | 0.5 | Partial" in text
    assert "**2** agree" in text and "**1** are p-values" in text
    rows[0]["status"] = "partial"
    with pytest.raises(ValueError, match="status"):
        standard_findings(rows, jobs, standard)
    jobs[0]["observed_step"] = "48067"
    with pytest.raises(ValueError, match="nine"):
        standard_findings(rows, jobs, standard)
    assert standard_findings([], [], []) == []


def test_low_report_requires_all_four_designs_and_full_test_size():
    rows = []
    for metric in ("auprc", "tpr", "fdp", *"ABCD"):
        size = "600" if metric in "ABCD" else "2400"
        for field in ["estimate"] if size == "600" else ["estimate", "lo", "hi"]:
            point = dict(estimate="0.5", lo="0.4", hi="0.6")[field]
            rows.append(
                dict(
                    table="3",
                    row="main-0",
                    metric=metric,
                    statistic=field,
                    available=size,
                    expected=size,
                    coverage="complete",
                    reduced="False",
                    kind="performance",
                    published=point,
                    measured=point,
                )
            )
    text = " ".join(low_report(rows))
    assert "2,400 reconstructed datasets" in text and "| D | 600" in text
    for wrong in ("missing", "partial", "reduced"):
        assert not low_report([dict(r, coverage=wrong) for r in rows])
    for bad in (
        rows[:-1],
        [*rows, rows[-1]],
        [*rows[:-1], dict(rows[-1], measured="0.6")],
        [dict(rows[0], available="240"), *rows[1:]],
        [dict(rows[0], measured="nan"), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            low_report(bad)


def _two_steps():
    first, full, grid = [], [], []
    for metric in ("auprc", "auroc", "tpr", "fdp", "exact"):
        first.append(
            dict(
                metric=metric,
                study="main",
                group="all",
                step="80000",
                baseline="48067",
                cases="720",
                effect="difference",
                baseline_value="0.36",
                value="0.38",
                estimate="0.02",
                lo="-0.01",
                hi="0.04",
            )
        )
        full.append(
            dict(
                metric=metric,
                method="paper-80000",
                baseline="paper-48067",
                cases="7200",
                baseline_value="0.35",
                value="0.39",
                estimate="0.04",
                lo="0.03",
                hi="0.05",
            )
        )
        for label, small, large in (("paper-48067", "0.36", "0.35"), ("paper-80000", "0.38", "0.39")):
            grid.append(
                dict(
                    metric=metric,
                    method=label,
                    group="all",
                    initial=small,
                    full=large,
                    initial_cases="720",
                    full_cases="7200",
                )
            )
    return first, full, grid


def test_final_change_uses_only_completed_paired_samples():
    initial, full, grid = _two_steps()
    before = [r for r in grid if r["method"] == "paper-48067"]
    assert not final_change([], [], before)
    sample = " ".join(final_change(initial, [], before))
    assert "720 datasets" in sample and "0.0200" in sample and "checkpoint_pairs.csv" in sample
    result = " ".join(final_change(initial, full, grid))
    assert "7,200 datasets" in result and "0.0400" in result and "full_main_contrasts.csv" in result
    assert "0.0200" not in result
    for data in ((initial, full, before), (initial, [], grid), ([], [], grid), ([], full, grid)):
        with pytest.raises(ValueError):
            final_change(*data)


@pytest.mark.parametrize(
    "changes",
    [
        {"cases": "720"},
        {"metric": "auroc"},
        {"value": "0.43"},
        {"lo": "0.06"},
        {"hi": "nan"},
        {"baseline": "36662"},
        {"baseline_value": "0.34", "value": "0.38"},
    ],
)
def test_final_change_rejects_mixed_grids_and_contrasts(changes):
    initial, full, grid = _two_steps()
    full[0].update(changes)
    with pytest.raises(ValueError):
        final_change(initial, full, grid)


def test_extended_counts_use_only_paired_trained_results():
    job = dict(
        study="main",
        method="main-0",
        role="model",
        complete="True",
        paper="7200",
        update="4000",
        weights="a" * 64,
        observed="720",
    )
    row = dict(study="main", method="main-0", records="7200", expected="7200", step="4000", sha256="a" * 64)
    jobs = [job, dict(job, method="main-1"), dict(job, role="control", method="lasso")]
    data = [row, dict(row, method="main-1", records="2400"), dict(row, method="lasso")]
    text = " ".join(extension_guide(jobs, data))
    assert "1 of 2" in text and "7,200 observations" in text and "including 720" in text
    for bad in ([row, row], [dict(row, sha256="b" * 64)], [dict(row, step="80000")]):
        with pytest.raises(ValueError):
            extension_guide(jobs, bad)


def calibration_rows():
    def item(table, row, metric, measured):
        return dict(
            table=table, row=row, metric=metric, measured=str(measured), available="10000", expected="10000"
        )

    metrics = dict(ece=0.01, deviation=0.03, auprc=0.651, within=9)
    rows = [item("8", "main-0", metric, score) for metric, score in metrics.items()]
    for field, groups in [("dependence", 4), ("n", 3), ("p", 3)]:
        rows.extend(item("17", f"{field}={i}", "main-0", 0.05) for i in range(groups))
    rows[-1]["measured"] = "0.050001"
    rows.append(item("17", "SNR=<1", "main-0", 0.2))
    return rows


def test_calibration_reconciles_ten_observable_groups_with_pooled_report():
    assert calibration_row(calibration_rows(), "main-0", 10000) == "0.01000 | 0.03000 | 0.6510 | 9 / 10"


@pytest.mark.parametrize(
    "index,key,value",
    [
        (0, "available", "1000"),
        (1, "measured", "0.001"),
        (3, "measured", "10"),
        (4, "row", "dependence=1"),
        (5, "measured", "nan"),
        (8, "metric", "large"),
    ],
)
def test_calibration_rejects_mixed_panels_or_inconsistent_groups(index, key, value):
    rows = calibration_rows()
    rows[index][key] = value
    with pytest.raises(ValueError):
        calibration_row(rows, "main-0", 10000)


def panels():
    rows, values = [], {}
    for model in ("main-0", "large"):
        for study, table, count, metrics in [
            ("known", "12", 1400, ("auprc", "fdp")),
            ("response", "13", 350, ("null_share", "tab_ratio")),
        ]:
            for metric in metrics:
                rows.append(
                    dict(
                        study=study,
                        method=model,
                        metric=metric,
                        initial_cases=count // 5,
                        full_cases=count,
                        initial=0.5,
                        full=0.54,
                    )
                )
                values[table, model, metric] = dict(
                    available=str(count // 5), expected=str(count), measured="0.5", published="0.514"
                )
    return rows, values


def test_openml_results_are_scoped_to_completed_extensions():
    rows, values = panels()
    assert not real_data([], values)
    data = real_data(rows, values)
    assert sum(line.startswith("| 1") for line in data) == 8
    assert sum("280 → 1,400" in line for line in data) == 4
    assert sum("70 → 350" in line for line in data) == 4
    small = real_data(rows[:2], values)
    assert not any("| Large |" in line for line in small)
    assert sum("| 0.5000 | 0.5400 | 0.514 |" in line for line in small) == 2


@pytest.mark.parametrize("key", ["initial_cases", "full_cases", "initial"])
def test_openml_summary_rejects_inconsistent_panels(key):
    rows, values = panels()
    rows[-1][key] = 0
    with pytest.raises(ValueError, match="panel mismatch"):
        real_data(rows, values)


def test_live_budget_separates_held_reserve_and_available():
    from scripts.bilan import budget_note

    obs = dict(
        through="2026-12-27T02:42:17+00:00",
        released_sessions=14,
        active_at_observation=True,
        cap=150,
        reserve=8,
        connected_time_units=63.0573,
        available_after_reserve=78.9427,
    )
    t = budget_note(obs)
    assert all(
        s in t
        for s in ["02:42 UTC", "14 released sessions and one active session", "63.06", "150", "78.94"]
    )
    assert "active session" not in budget_note(dict(obs, active_at_observation=False))
    assert "78.94" not in budget_note(dict(obs, unreconciled_display=True))
    changed = dict(obs, remaining_before_reserve=84.7, available_after_reserve=76.7)
    assert "65.30 units" in budget_note(changed) and "76.70 units" in budget_note(changed)
    assert "65.30" not in budget_note(dict(changed, unreconciled_display=True))
    assert "change in the available balance" not in budget_note(dict(obs, remaining_before_reserve=86.9427))


def test_paired_prediction_report():
    from scripts.bilan import prediction_panel

    row = dict(
        model="main-0",
        step=48067,
        group="all",
        cases=144,
        replicates=1,
        measure="bma_tab",
        estimate=0.97,
        lo=0.94,
        hi=0.99,
    )
    assert not prediction_panel([dict(row, group="A")])
    assert any("0.9700" in line for line in prediction_panel([row]))
    with pytest.raises(ValueError):
        prediction_panel([dict(row, cases=145)])
    with pytest.raises(ValueError):
        prediction_panel([dict(row, lo=-1)])


def test_standalone_prediction_measures_keep_all_repeats_even_with_a_shorter_control():
    from scripts.bilan import prediction_without_tabpfn

    common = dict(
        table="9",
        row="main-0",
        statistic="estimate",
        available="7200",
        expected="7200",
        coverage="reduced",
        reduced="True",
    )
    extended = [
        dict(common, metric="mpm_oracle", measured="1.133", published="1.087"),
        dict(common, metric="crps", measured="1.45", published="1.228"),
    ]
    primary = [dict(x, coverage="complete", reduced="False", measured="1.21") for x in extended]
    paired = dict(model="main-0", step="4000", cases="720", replicates="5", mpm_oracle="1.3", crps="1.4")
    text = "\n".join(prediction_without_tabpfn(extended, primary, [paired]))
    assert "7,200 test datasets" in text and "1.1330" in text and "1.4500" in text
    assert "4,000" in text and "80,000" in text and text.count("1.2100") == 2
    assert not prediction_without_tabpfn([], [dict(r, coverage="partial") for r in primary], [paired])
    complete = dict(paired, cases="7200", replicates="50", mpm_oracle="1.133", crps="1.45")
    assert prediction_without_tabpfn(extended, [], [complete])
    with pytest.raises(ValueError, match="Different standalone"):
        prediction_without_tabpfn(extended, [], [dict(complete, crps="1.47")])
    with pytest.raises(ValueError, match="Missing Table 9"):
        prediction_without_tabpfn(extended[:1], [], [])
    for bad in ([*extended, extended[0]], primary, [dict(r, available="7199") for r in extended]):
        with pytest.raises(ValueError, match="Inconsistent Table 9"):
            prediction_without_tabpfn(bad, [], [])


def test_training_guide_distinguishes_the_same_model_in_two_plans():
    from scripts.bilan import training_guide

    plan = [
        dict(profile="paper", model="main-0", updates="80000", target_cells="350000", cells="27999116703"),
        dict(profile="budget", model="main-0", updates="4000", target_cells="16000", cells="110467899"),
    ]
    saved = {
        ("paper", "main-0"): dict(step="53330", steps="80000", tasks="7777339", complete="False"),
        ("budget", "main-0"): dict(step="4000", steps="4000", tasks="24332", complete="True"),
    }
    doc = "\n".join(training_guide(plan, saved))
    assert "| Main | 53,330 | 80,000 | 350,000 | 7,777,339 |" in doc
    assert "| Reduced | 4,000 | 4,000 | 16,000 | 24,332 |" in doc
    assert "0.39%" in doc
    assert "57,330" not in doc
    assert "| Reduced | — |" in "\n".join(training_guide(plan, {}))
    saved["paper", "main-0"]["complete"] = "True"
    with pytest.raises(ValueError, match="Inconsistent"):
        training_guide(plan, saved)


def test_sweep_uses_one_common_panel_and_the_right_cell_denominator():
    from scripts.bilan import interaction_table

    def panel(n):
        return {
            ("6", f"omega-{w:02d}-{seed}", metric): dict(
                available=str(n if metric == "auprc" else n // 30),
                expected="3000" if metric == "auprc" else "100",
                measured="0.6" if n == 600 else "0.61",
                published="0.805",
            )
            for w in [0, 1, 3, 12, 30]
            for seed in range(2 if w else 1)
            for metric in ("auprc", "det_1000")
        }

    initial, expanded = panel(600), panel(3000)
    assert interaction_table({}, expanded) == []
    table = "\n".join(interaction_table(initial, expanded))
    assert "3,000 cases" in table and "100 cases" in table and table.count("0.6100") == 18
    key = "6", "omega-30-1", "det_1000"
    expanded[key]["available"] = "99"
    table = "\n".join(interaction_table(initial, expanded))
    assert "600 cases" in table and "20 cases" in table and table.count("0.6000") == 18
    initial[key]["expected"] = "3000"
    with pytest.raises(ValueError, match="Inconsistent Table 6"):
        interaction_table(initial, expanded)


def test_large_and_standard_use_the_same_interval_in_tables_two_and_fifteen():
    from scripts.bilan import large_comparison

    def make(n):
        fixed = dict(available=str(n), expected="7200", reduced="True")
        rows = [
            dict(table="1", row=name, metric="auprc", statistic="estimate", measured=x, **fixed)
            for name, x in [("main-0", "0.61"), ("large", "0.64")]
        ]
        return rows + [
            dict(table=t, row="large-vs-main-0", metric="delta", statistic=s, measured=x, **fixed)
            for t in ("2", "15")
            for s, x in [("estimate", "0.03"), ("lo", "0.02"), ("hi", "0.04")]
        ]

    initial, expanded = make(720), make(7200)
    trials = [(720, "budget/report", initial), (7200, "extended", expanded)]
    assert large_comparison([]) == []
    assert "\n".join(large_comparison(trials)).count("0.0300 [0.0200, 0.0400]") == 2
    expanded[1]["available"] = "7100"
    assert "extended/comparison.csv" not in "\n".join(large_comparison(trials))
    initial[-1]["measured"] = "0.041"
    with pytest.raises(ValueError, match="Invalid reduced"):
        large_comparison(trials)


def test_table_one_final_results_are_consistent_with_grid_and_primary_ledger():
    from scripts.bilan import main_report

    stats = dict(estimate="0.5", lo="0.4", hi="0.6")
    metrics = ("auprc", "auroc", "tpr", "fdp", "exact")
    rows = [
        dict(
            step="80000", method="paper-80000", metric=k, final="True", cases="7200", draws="2000", **stats
        )
        for k in metrics
    ]
    grid = [
        dict(step="80000", method="paper-80000", metric=k, group="all", full="0.5", full_cases="7200")
        for k in metrics
    ]
    paper = [
        dict(
            table="1",
            row="main-0",
            metric=k,
            statistic=s,
            kind="performance",
            coverage="complete",
            reduced="False",
            available="7200",
            measured=v,
            published=v,
        )
        for k in metrics
        for s, v in stats.items()
    ]
    assert "final model at 80,000 steps" in "\n".join(main_report(rows, grid, paper))
    with pytest.raises(ValueError, match="Incomplete"):
        main_report(rows[1:], grid, paper)
    with pytest.raises(ValueError, match="Inconsistent"):
        main_report([*rows, rows[0]], grid, paper)
    paper[1]["measured"] = "0.401"
    with pytest.raises(ValueError, match="Different primary"):
        main_report(rows, grid, paper)


def test_table11_uses_matched_support_counts_with_a_separate_published_denominator():
    from scripts.bilan import recovery_progress

    ref = {
        ("11", "main-0", "exact_C800"): dict(
            available="90", expected="540", measured="0", published="0.244"
        )
    }
    rows = [
        dict(study="support", group="C-800", step=k, cases="90", metric=m, estimate=v, statistic="mean")
        for k, count in [(4000, 0), (48067, 24)]
        for m, v in (("exact", count / 90), ("fnr", 0.25), ("fpr", 0.005))
    ]
    assert recovery_progress([], {}) == []
    txt = "\n".join(recovery_progress(rows, ref))
    assert "| Main | 48,067 | 24 / 90 | 0.2667 | 0.2500 | 0.00500 |" in txt
    assert "0.244 on 540 datasets" in txt
    with pytest.raises(ValueError, match="Incomplete"):
        recovery_progress(rows[:-1], ref)
    with pytest.raises(ValueError, match="Invalid"):
        recovery_progress([*rows, rows[-1]], ref)
    for bad in (dict(cases=540), dict(estimate=0.23), dict(estimate=1.1)):
        with pytest.raises(ValueError, match="Table 11"):
            recovery_progress([dict(rows[0], **bad), *rows[1:]], ref)


def test_paired_detection_counts_keep_datasets_as_the_unit_of_observation():
    from scripts.bilan import interaction_progress

    rows = [
        dict(study="sweep", metric="hit34", group=group, step=step, cases="20", estimate=score)
        for step, score in (("4000", "0"), ("36662", "0.975"))
        for group in ("n=800,snr=5", "n=1000,snr=20")
    ]
    assert interaction_progress([]) == []
    assert "| Main | 36,662 | 39 / 40 | 39 / 40 |" in interaction_progress(rows)
    with pytest.raises(ValueError, match="Both interaction"):
        interaction_progress(rows[:-1])
    with pytest.raises(ValueError, match="Invalid paired"):
        interaction_progress([*rows, rows[0]])
    rows[1]["estimate"] = "0.969"
    with pytest.raises(ValueError, match="Invalid paired"):
        interaction_progress(rows)


def test_conditional_false_discoveries_include_empty_selections_only_in_fdr():
    from scripts.bilan import knockoff_context

    rows = []
    estimates = {}
    for group in ("small", "big"):
        for kind in ("exact", "second"):
            for level in ("10", "20"):
                r = dict(
                    method="knockoff",
                    group=group,
                    construction=kind,
                    nominal=str(int(level) / 100),
                    n="200",
                    nonempty="30",
                    fraction_nonempty="0.15",
                    fdr="0.03",
                    mean_fdp_conditional="0.20",
                    power="0.08",
                )
                rows.append(r)
                for field in ("fdr", "power"):
                    estimates["10", f"{group}-{kind}-knockoff", f"{field}_{level}"] = dict(
                        available=r["n"], measured=r[field]
                    )
    story = " ".join(knockoff_context(rows, estimates, "extended"))
    assert "30 of 200" in story and "20.00%" in story and "3.00%" in story
    with pytest.raises(ValueError, match="Incomplete"):
        knockoff_context(rows[:-1], estimates, "extended")
    for bad in (dict(nonempty="31"), dict(mean_fdp_conditional="0.03"), dict(power="0.09")):
        with pytest.raises(ValueError, match="Table 10"):
            knockoff_context([dict(rows[0], **bad), *rows[1:]], estimates, "extended")


def test_knockoff_table_pairs_constructions_without_double_counting():
    from scripts.bilan import knockoff_table

    def make(scale):
        return {
            ("10", f"{group}-{construction}-knockoff", stat): dict(
                available=str(target // scale), expected=str(target), measured="0.11", published="0.12"
            )
            for group, target in [("small", 3200), ("big", 1600)]
            for construction in ("exact", "second")
            for stat in ("fdr_10", "fdr_20", "power_10", "power_20")
        }

    initial, expanded = make(10), make(1)
    assert knockoff_table({}, {}) == []
    doc = "\n".join(knockoff_table(initial, expanded))
    assert "4,800 datasets" in doc and doc.count(" | 3,200 | ") == 4 and doc.count(" | 1,600 | ") == 4
    expanded.popitem()
    assert "480 datasets" in "\n".join(knockoff_table(initial, expanded))
    initial["10", "small-exact-knockoff", "power_10"]["measured"] = "-1"
    with pytest.raises(ValueError, match="Table 10"):
        knockoff_table(initial, expanded)


def test_budget_overview_counts_the_two_gp_snapshots_only_once():
    from scripts.bilan import adapted_training
    from selectpfn.train import REGISTRY, config

    training = []
    saved = {}
    for model in REGISTRY:
        updates = config(model)["steps"]
        for p, cells, k in [("paper", 350000, updates), ("budget", 16000, updates // 20)]:
            training.append(dict(model=model, profile=p, target_cells=cells, updates=k))
            saved[p, model] = dict(step=k, steps=k, complete="True")
    saved["budget", "large"].update(step=2000, complete="False")
    text = "\n".join(adapted_training(training, saved))
    assert "Large network | 0 / 1 | 6,000 | 120,000 |" in text
    assert "standard network | 1 / 1 | 5,000 | 100,000 |" in text
    assert "Table 6 | 9 / 9 | 2,000 | 40,000 |" in text
    with pytest.raises(ValueError, match="training plan"):
        adapted_training(training + training[-1:], saved)
    with pytest.raises(ValueError, match="training plan"):
        adapted_training(training[:-2], saved)
    saved["budget", "large"]["complete"] = "True"
    with pytest.raises(ValueError, match="Inconsistent"):
        adapted_training(training, saved)


def test_interaction_diagnostic_uses_both_snr_levels_and_the_same_fit():
    from scripts.bilan import interaction_check

    rows = [
        dict(
            model="omega-30-0",
            n=size,
            snr=snr,
            cases=100,
            steps=2000,
            full_schedule="False",
            none=100,
            one=0,
            both=0,
            slots=200,
            hits=0,
            mean_probability=0.02,
            max_probability=0.28,
            detection=0,
        )
        for size, snr in [(1000, 20), (800, 5)]
    ]
    ref = {
        ("6", "omega-30-0", m): dict(available=100, expected=100, measured=0)
        for m in ("det_800", "det_1000")
    }

    def check(data):
        return "\n".join(interaction_check(data, ref, ["omega-30-0"], 100, "extended"))

    assert "200 datasets across two settings" in check(rows)
    assert "0.2800" in check(rows)
    assert "extended/omega_conditions.csv" in check(rows)
    with pytest.raises(ValueError, match="condition"):
        check(rows[:1])
    for param in (dict(one=1), dict(mean_probability=0.3), dict(max_probability=0.78), dict(steps=40000)):
        with pytest.raises(ValueError, match="counts"):
            check([rows[0], dict(rows[1], **param)])
    ref["6", "omega-30-0", "det_800"]["measured"] = 0.1
    with pytest.raises(ValueError, match="counts"):
        check(rows)


def test_seed_table_requires_complete_equal_grids_and_sample_sd():
    from scripts.bilan import seed_table

    def item(name, value, n="7200", stat="estimate"):
        return dict(
            table="11",
            kind="performance",
            metric="auprc",
            row=name,
            statistic=stat,
            available=n,
            expected=n,
            published="0.750" if stat == "estimate" else "0.003",
            measured=str(value),
            coverage="reduced",
        )

    rows = [item(f"main-{seed}", v) for seed, v in enumerate([0.5, 0.6, 0.7])]
    rows += [item("mean", 0.6, "21600"), item("mean", 0.1, "21600", "sd")]
    assert "0.6000 ± 0.1000 | 0.750 ± 0.003" in "\n".join(seed_table(rows))
    assert seed_table(rows[1:]) == []
    assert seed_table([dict(rows[0], available="720"), *rows[1:]]) == []
    for key in ("measured", "coverage", "expected"):
        with pytest.raises(ValueError):
            seed_table([*rows[:-1], dict(rows[-1], **{key: "0"})])
    with pytest.raises(ValueError):
        seed_table([dict(rows[0], coverage="complete"), *rows[1:]])


def test_long_gp_estimates_require_all_matched_cases_and_same_metrics():
    from scripts.bilan import gp_table

    metrics = dict(mae=0.1, agreement=0.52, unambiguous=0.61, randomized=0.57, nll_gap=0.08)
    row = dict(
        profile="compact",
        method="gp-25k",
        step="25000",
        target_cells="16000",
        unambiguous_cases="1740",
        task_count="2000",
        **metrics,
    )
    observations = []
    for field, x in metrics.items():
        cell = dict(
            table="7",
            row="gp-25k",
            metric=field,
            coverage="reduced",
            reduced="True",
            available="2000",
            expected="2000",
        )
        for stat, value in [("estimate", x), ("lo", x - 0.01), ("hi", x + 0.01)]:
            if field != "nll_gap" or stat == "estimate":
                observations.append(
                    dict(cell, statistic=stat, measured=str(value), published=str(value + 0.05))
                )
    text = "\n".join(gp_table([row], observations))
    assert "25,000" in text and "1,740" in text and "0.5200 [0.5100, 0.5300]" in text
    assert "Only the first evaluation is available" in text
    second = [dict(cell, row="gp-100k") for cell in observations]
    complete = gp_table([row, dict(row, step=100000, method="gp-100k")], observations + second)
    assert "Both evaluations are available" in "\n".join(complete)
    counted = dict(row, exact_cases=1040, missed_only=500, extra_only=400, both_errors=60)
    assert "25,000 | 1,040 | 500 | 400 | 60 | 2,000" in "\n".join(gp_table([counted], observations))
    for wrong in (
        dict(row, missed_only=1),
        dict(counted, extra_only=401),
        dict(counted, extra_only=399, exact_cases=1041),
        dict(counted, extra_only=461, both_errors=-1),
    ):
        with pytest.raises(ValueError, match="GP set outcomes"):
            gp_table([wrong], observations)
    assert "0.0800 | 0.130" in text
    for data in [
        [row, row],
        [dict(row, step="1250")],
        [dict(row, agreement=0.53)],
        [dict(row, task_count="500")],
        [dict(row, unambiguous_cases=2001)],
    ]:
        with pytest.raises(ValueError):
            gp_table(data, observations)
    for change in (dict(available=500), dict(reduced="False"), dict(coverage="full")):
        with pytest.raises(ValueError):
            gp_table([row], [dict(observations[0], **change), *observations[1:]])


def test_gp_progress_keeps_training_pairs_and_case_counts_distinct():
    from scripts.bilan import gp_progress

    def stage(profile, method, step, agreement):
        return dict(
            profile=profile,
            method=method,
            step=step,
            task_count=2000,
            target_cells=16000,
            agreement=agreement,
        )

    def pair(after, before):
        delta = after["agreement"] - before["agreement"]
        return dict(
            profile=after["profile"],
            method=after["method"],
            reference_profile=before["profile"],
            reference_method=before["method"],
            grid=2000,
            cases=2000,
            metric="agreement",
            value=after["agreement"],
            baseline_value=before["agreement"],
            estimate=delta,
            lo=delta - 0.02,
            hi=delta + 0.02,
        )

    a = stage("budget", "gp-25k", 1250, 0.189)
    b = stage("budget", "gp-100k", 5000, 0.4)
    c = stage("compact", "gp-25k", 25000, 0.5885)
    d = stage("compact", "gp-100k", 100000, 0.55)
    first = pair(c, a)
    pairs = [first, pair(d, b), pair(d, c), dict(first, grid=500, cases=500)]
    assert gp_progress([a, b], pairs) == []
    initial = "\n".join(gp_progress([a, b, c], pairs))
    assert "1,250 → 25,000 | +39.95 | [37.95, 41.95]" in initial and "100,000" not in initial
    complete = "\n".join(gp_progress([a, b, c, d], pairs))
    assert "Same training run | 25,000 → 100,000 | -3.85" in complete
    assert "Two training runs | 5,000 → 100,000 | +15.00" in complete
    for bad in (
        [],
        [first, first],
        [dict(first, cases=500)],
        [dict(first, hi=0.1)],
        [dict(first, value=0.58)],
        [dict(first, estimate=0.39)],
        [dict(first, lo="nan")],
    ):
        with pytest.raises(ValueError):
            gp_progress([a, c], bad)
    for bad in (a, dict(c, step=100000), dict(c, target_cells=32000)):
        with pytest.raises(ValueError):
            gp_progress([a, bad], pairs)


def test_training_guide_uses_final_weights_after_training(tmp_path):
    from scripts.bilan import training_notebooks

    text = " ".join(training_notebooks(tmp_path, 56789))
    assert "l4_fit notebook 56789" in text and "separate branch" in text
    text = " ".join(training_notebooks(tmp_path, 80000))
    assert "80,000" in text and "l4_fit" not in text


def test_reject_panel_that_changed_after_replay(tmp_path):
    from scripts.bilan import check_panels, filehash

    where = tmp_path / "panels" / "summary.csv"
    where.parent.mkdir()
    where.write_text("test")
    manifest = {"panels": {"files": {"summary.csv": filehash(where)}}}
    check_panels(tmp_path, manifest)
    where.write_text("changed")
    with pytest.raises(ValueError, match="Different evaluation"):
        check_panels(tmp_path, manifest)
