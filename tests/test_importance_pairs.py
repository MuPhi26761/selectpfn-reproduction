import json

import pytest

from scripts import importance_pairs as ip
from scripts.bilan import importance_comparisons
from scripts.budget_panel import put
from scripts.release_status import read


def fixture(root):
    """Make deterministic paired scores with training order reversed in one file."""
    for study, spec in ip.plan().items():
        cases = {c.key: dict(c.metadata(), fingerprint=c.key) for c in ip.grid(study, 1)}
        method = spec["method"]
        meta = dict(
            study=study,
            method=method,
            options={},
            device="mlx",
            precision="fp32",
            ensemble=spec["ensemble"],
        )
        ref = {}
        for k, case in cases.items():
            row = dict(
                case,
                method=method,
                method_seed=str(ip.seed(k, method) % (2**31 - 1)),
                backend="mlx",
                precision="fp32",
                ensemble=spec["ensemble"],
                auprc=0.5,
            )
            ref[k] = (json.dumps(row) + "\n").encode()
        put(root / "budget", study, method, meta, ref)
        for folder, step, digest in [("budget", 4000, "a" * 64), ("full", 80000, "f" * 64)]:
            cfg = dict(
                study=study,
                method=ip.MODEL,
                sha256=digest,
                config={"seed": 0},
                full_schedule=step == 80000,
                step=step,
            )
            data = {}
            for k, case in reversed(cases.items()):
                score = 0.5 if step == 4000 else 0.75
                row = dict(case, method=ip.MODEL, step=step, model=digest[:16], auprc=score, active=[0])
                data[k] = (json.dumps(row) + "\n").encode()
            put(root / folder, study, ip.MODEL, cfg, data)
    return root / "full", root / "budget", root


def eight_estimates(root, take):
    from scripts import permutation_panel as pp

    values = {}
    for k, cfg in pp.cases().items():
        if not take(cfg):
            continue
        entry = dict(
            cfg,
            fingerprint=k,
            method=pp.METHOD,
            ensemble=8,
            backend="mlx",
            precision="fp32",
            method_seed=str(pp.seed(k, pp.METHOD) % (2**31 - 1)),
            auprc=0.625,
            auroc=0.625,
        )
        values[k] = (json.dumps(entry) + "\n").encode()
    put(root, "main", pp.METHOD, pp.HEADER, values)
    return values


@pytest.mark.parametrize("widths", [(50,), (50, 200), (50, 200, 500)])
def test_permutation_width_freeze_uses_complete_paired_strata(tmp_path, widths):
    from scripts import permutation_panel as pp
    from scripts.bilan import permutation_comparisons

    primary, budget, out = fixture(tmp_path)
    first = next(iter(pp.cases()))
    anchor, live, frozen = (out / n for n in ("original", "live", "frozen"))
    eight_estimates(anchor, lambda c: c["key"] == first)
    extra = pp.groups(500)[1][1]
    eight_estimates(live, lambda c: c["p"] in widths or c["key"] == extra)
    assert pp.freeze(live, anchor, frozen) == list(widths)
    assert len(pp.inspect(frozen, strict=True)) == 48 * len(widths)
    (status,) = pp.evaluate(primary, budget, anchor, frozen, out)
    assert status["cases"] == 48 * len(widths) and not status["complete"] and status["planned"] == 1440
    report_rows = read(out / pp.TABLE)
    assert all(float(r["estimate"]) == 0.125 and r["wins"] == r["cases"] for r in report_rows)
    content = "\n".join(permutation_comparisons(report_rows))
    assert "50 | 48 | 0,7500 | 0,5000 | 0,6250 | 0,1250" in content
    assert ("Toutes | 144" in content) == (len(widths) == 3)
    for invalid in (
        report_rows[1:],
        report_rows + [report_rows[0]],
        [dict(report_rows[0], wins=47), *report_rows[1:]],
        [dict(report_rows[0], estimate=0.2), *report_rows[1:]],
    ):
        with pytest.raises(ValueError):
            permutation_comparisons(invalid)


def test_permutation_width_rejects_modified_anchor_inconsistent_tasks_and_wrong_backend(tmp_path):
    from scripts import permutation_panel as pp

    primary, budget, out = fixture(tmp_path)
    first = next(iter(pp.cases()))
    anchor, live, partial = (out / n for n in ("original", "live", "partial"))
    eight_estimates(anchor, lambda c: c["key"] == first)
    raw = eight_estimates(live, lambda c: c["p"] == 50)
    eight_estimates(partial, lambda c: c["p"] == 50 and c["key"] != first)
    assert pp.freeze(partial, anchor, out / "snapshot") == []
    with pytest.raises(ValueError, match="Incomplete"):
        pp.evaluate(primary, budget, anchor, partial, out)
    path = live / "main/tab_perm.jsonl"
    initial = json.loads(raw[first])
    path.write_bytes(
        (json.dumps(dict(initial, auprc=0.1)) + "\n").encode() + b"".join(list(raw.values())[1:])
    )
    with pytest.raises(ValueError, match="changed"):
        pp.freeze(live, anchor, out / "changed")
    key = list(raw)[-1]
    for edit, message in [
        (dict(fingerprint="other"), "Mismatched"),
        (dict(method_seed="wrong"), "Invalid permutation"),
        (dict(precision="fp16"), "Invalid permutation"),
        (dict(ensemble=1), "Ensemble differs"),
        (dict(auroc=1.1), "Invalid permutation"),
    ]:
        modified = dict(json.loads(raw[key]), **edit)
        path.write_bytes(b"".join(list(raw.values())[:-1]) + (json.dumps(modified) + "\n").encode())
        with pytest.raises(ValueError, match=message):
            pp.evaluate(primary, budget, anchor, live, out)


def test_permutation_launcher_preserves_existing_measurement_and_stops_at_width(tmp_path, monkeypatch):
    from scripts import permutation_panel as pp
    from selectpfn import bench

    monkeypatch.chdir(tmp_path)
    test_root = tmp_path / "live"
    monkeypatch.setattr(pp, "ROOT", test_root)
    for key in (
        "TAB_DEVICE",
        "TAB_ENSEMBLE",
        "TAB_METAL_PRECISION",
        "TAB_CHUNK_CELLS",
        "MLX_ENABLE_TF32",
        "SELECTPFN_PACE",
    ):
        monkeypatch.setenv(key, "")
    keys = list(pp.cases())
    anchor = eight_estimates(tmp_path / "results", lambda c: c["key"] == keys[0])
    all_data = eight_estimates(tmp_path / "fixtures", lambda c: True)
    added = []

    def fake_run(study, method, *, reps, root, shard, shards, minutes):
        assert (study, method, reps, root, shards) == ("main", pp.METHOD, 1, test_root, 18)
        assert 0 < minutes <= 3 and pp.os.environ["TAB_ENSEMBLE"] == "8"
        path = root / "main" / f"tab_perm.{shard}-of-18.jsonl"
        path.with_suffix(".meta.json").write_text(json.dumps(pp.HEADER))
        existing = pp.inspect(root)
        assert existing[keys[0]] == anchor[keys[0]]
        with path.open("ab") as f:
            for k in keys[shard::shards]:
                if k not in existing:
                    added.append(k)
                    f.write(all_data[k])

    monkeypatch.setattr(bench, "run", fake_run)
    pp.extend(50, 0)
    assert not test_root.exists()
    pp.extend(50, 3)
    pp.extend(50, 3)
    assert len(added) == 47 and set(added) == set(pp.groups(50)[1]) - {keys[0]}
    pp.extend(200, 3)
    assert len(added) == 95 and len(pp.inspect(test_root)) == 96


def report(rows, step):
    output = []
    for r in rows:
        if r["step"] != str(step) or r["design"] != "all":
            continue
        for statistic in ("estimate", "lo", "hi", "p"):
            output.append(
                dict(
                    table=r["table"],
                    row="main-0-vs-" + r["method"],
                    expected=r["target"],
                    available=r["cases"],
                    published="0.147" if r["table"] == "15" else "0.090",
                    metric="p" if statistic == "p" else "delta",
                    statistic="estimate" if statistic == "p" else statistic,
                    measured=r["wilcoxon_p" if statistic == "p" else statistic],
                )
            )
    return output


def test_balanced_pairs_stay_partial_and_keep_raw_ranks(tmp_path):
    counts = ip.evaluate(*fixture(tmp_path))
    assert [(r["cases"], r["planned"], r["complete"]) for r in counts] == [
        (144, 1440, False),
        (48, 960, False),
    ]
    rows = read(tmp_path / ip.TABLE)
    assert len(rows) == 20
    for r in rows:
        assert r["ensemble"] == ("1" if r["table"] == "15" else "8")
        assert r["ties" if r["step"] == "4000" else "wins"] == r["cases"]
        assert float(r["estimate"]) == (0 if r["step"] == "4000" else 0.25)
        assert bool(r["wilcoxon_p"]) == (r["design"] == "all")
    full, small = report(rows, 80000), report(rows, 4000)
    full[0].update(available="1", measured="-0.5")
    prose = "\n".join(importance_comparisons(rows, full, small))
    assert "144 / 1 440" in prose and "48 / 960" in prose and "0,2500" in prose
    with pytest.raises(ValueError):
        ip.summaries(rows[:-1], full, small)
    with pytest.raises(ValueError):
        ip.summaries(rows + rows[:1], full, small)
    full[-1]["measured"] = "1"
    with pytest.raises(ValueError, match="registered comparison"):
        ip.summaries(rows, full, small)


@pytest.mark.parametrize(
    "filename,change",
    [
        ("budget/main/tab_perm", {"ensemble": 8}),
        ("budget/low/tab_shap", {"method_seed": "0"}),
        ("full/main/main-0", {"active": [1]}),
        ("budget/low/main-0", {"fingerprint": "unknown"}),
        ("budget/main/main-0", {"step": 80000}),
        ("full/low/main-0", {"model": "x" * 16}),
    ],
)
def test_mixed_ensembles_weights_and_unpaired_inputs_are_rejected(tmp_path, filename, change):
    work = fixture(tmp_path)
    p = tmp_path / (filename + ".jsonl")
    rows = p.read_text().splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), **change})
    p.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError):
        ip.evaluate(*work)
