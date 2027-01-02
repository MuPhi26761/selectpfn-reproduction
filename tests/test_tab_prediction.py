import json

import pytest

from scripts import tab_prediction as study
from selectpfn.data import seed


def example(key="simulation/A/100/50/0/1/0"):
    common = dict(
        key=key,
        design="A",
        rep=0,
        n=100,
        p=50,
        rho=0,
        snr=1,
        data_seed="1234",
        fingerprint="train",
        test_fingerprint="test",
    )
    model = dict(
        common,
        method="main-0",
        step=4000,
        model="a" * 16,
        draws=64,
        bma_rmse=3.0,
        rmse=3.0,
        ratio_noise=1.5,
        oracle_rmse=2.0,
    )
    tab = dict(
        common,
        method="tab_all",
        ensemble=8,
        backend="mlx",
        precision="fp32",
        method_seed=str(seed(key, "tab_all") % (2**31 - 1)),
        rmse=4.0,
        ratio_noise=2.0,
        oracle_rmse=2.5,
    )
    return model, tab


def pairs(model, tab):
    return study.paired_ratios(
        {model["key"]: json.dumps(model)}, {tab["key"]: json.dumps(tab)}, "main-0", 4000, "a" * 64
    )


def test_ratios_compare_like_predictors():
    model, control = example()
    assert pairs(model, control) == dict(bma_tab=[0.75], oracle_tab_oracle=[0.8])
    assert len(study.keys(1)) == 144
    assert len(study.keys(5)) == 720
    assert study.keys(1) == study.keys(5)[:144]
    with pytest.raises(ValueError):
        study.keys(2)


def test_whole_prediction_control_is_frozen_once_and_keeps_raw_inputs(tmp_path):
    local, live = tmp_path / "local", tmp_path / "live"
    records = {}
    for case in list(study.grid("prediction", 10))[:721]:
        _, r = example(case.key)
        r.update(case.metadata())
        records[case.key] = (json.dumps(r) + "\n").encode()
    initial = {k: records[k] for k in study.keys(1)}

    def store(folder, rows):
        study.put(folder, "prediction", "tab_all", study.CONTROL_HEADER, rows)

    store(local, initial)
    store(live, records)
    path = "prediction/tab_all.jsonl"
    with (live / path).open("ab") as f:
        f.write(b'{"step":')
    frozen = tmp_path / "frozen"
    assert study.primary_control(local, live, frozen) == 5
    assert (frozen / path).read_bytes() == b"".join(records[k] for k in study.keys(5))
    assert (local / path).read_bytes() == b"".join(initial.values())
    assert (live / path).read_bytes() == b"".join(records.values()) + b'{"step":'
    assert study.primary_control(frozen, live, tmp_path / "unchanged") == 0
    assert not (tmp_path / "unchanged").exists()
    for index, field, value, message in (
        (0, "rmse", 1.12, "initial records"),
        (170, "method_seed", "wrong", "Invalid TabPFN"),
        (505, "test_fingerprint", "", "Invalid TabPFN"),
        (719, "oracle_rmse", -1, "Invalid TabPFN"),
    ):
        k = study.keys(5)[index]
        row = dict(json.loads(records[k]), **{field: value})
        bad = tmp_path / field
        store(bad, {**records, k: (json.dumps(row) + "\n").encode()})
        with pytest.raises(ValueError, match=message):
            study.primary_control(local, bad, tmp_path / "never-written")


@pytest.mark.parametrize(
    "name,value",
    [
        ("fingerprint", "other"),
        ("test_fingerprint", "other"),
        ("test_fingerprint", ""),
        ("ensemble", 1),
        ("method_seed", "1"),
        ("rmse", 0),
        ("ratio_noise", 1.0),
        ("oracle_rmse", float("nan")),
        ("method", "tab_perm"),
        ("backend", "cpu"),
        ("design", "D"),
        ("rep", 1),
        ("precision", "bf16"),
    ],
)
def test_reject_nonmatching_controls(name, value):
    model, control = example()
    control[name] = value
    with pytest.raises(ValueError):
        pairs(model, control)


@pytest.mark.parametrize(
    "name,value", [("draws", 32), ("step", 80000), ("model", "0" * 16), ("bma_rmse", 12.0)]
)
def test_reject_model_changes(name, value):
    model, control = example()
    model[name] = value
    with pytest.raises(ValueError):
        pairs(model, control)


def test_frozen_partial_extensions_and_identical_prefix(tmp_path):
    base = tmp_path / "base"
    dest = tmp_path / "frozen"
    new = tmp_path / "new"
    hdr = study.CONTROL_HEADER
    raw = {k: (json.dumps(example(k)[1]) + "\n").encode() for k in study.keys(5)}
    small = dict(list(raw.items())[:144])
    study.put(base, study.STUDY, study.CONTROL, hdr, small)
    study.put(new, study.STUDY, study.CONTROL, hdr, dict(list(raw.items())[:-1]))
    assert not study.frozen_prefix(base, new, dest, study.CONTROL)
    assert not dest.exists()
    with (new / "prediction/tab_all.jsonl").open("ab") as f:
        f.write(list(raw.values())[-1])
    assert study.frozen_prefix(base, new, dest, study.CONTROL)
    assert study.selected(dest, study.STUDY, study.CONTROL, study.keys(5), strict=True) == (hdr, raw)
    with pytest.raises(ValueError, match="initial"):
        study.compare_prefix(
            (hdr, small), (hdr, dict(raw, **{next(iter(small)): b"changed"})), study.CONTROL
        )
    with pytest.raises(ValueError, match="settings"):
        study.compare_prefix((hdr, small), (dict(hdr, device="cpu"), raw), study.CONTROL)


def test_extension_retains_whole_paired_grids(tmp_path):
    header = study.CONTROL_HEADER
    control = study.CONTROL
    keys = study.keys(10)
    stored = {k: (json.dumps(example(k)[1]) + "\n").encode() for k in keys}
    assert len(keys) == 1440
    assert study.through(keys[:-1], 10) == 5
    with pytest.raises(ValueError, match="nonconsecutive"):
        study.through(keys[1:], 10)
    source, dest, first = (tmp_path / name for name in ("source", "frozen", "first"))
    study.put(first, study.STUDY, control, header, {k: stored[k] for k in keys[:144]})
    study.put(source, study.STUDY, control, header, stored)
    assert study.frozen_prefix(first, source, dest, control, 10) == 10
    assert study.frozen_grid(dest, control, 50) == (header, stored)
    with pytest.raises(ValueError, match="Unexpected key"):
        study.frozen_grid(dest, control, 5)
    with pytest.raises(ValueError, match="registered"):
        study.keys(True)


def test_pooled_table9_uses_ratio_of_means_before_geometric_average():
    import math

    from scripts.bilan import table9_panel

    header = dict(
        study=study.STUDY,
        method="main-0",
        device="mlx",
        precision="bf16",
        draws=64,
        packed=True,
        step=4000,
        full_schedule=False,
        sha256="a" * 64,
    )
    left, right = {}, {}
    for case in study.grid("prediction", 5):
        a, b = example(case.key)
        a.update(case.metadata())
        b.update(case.metadata())
        a.update(mpm_rmse=4, crps=0.25)
        if case.rep == 4:
            b.update(rmse=1.0, ratio_noise=0.5)
        left[case.key] = (json.dumps(a) + "\n").encode()
        right[case.key] = (json.dumps(b) + "\n").encode()
    ratios = study.paired_ratios(left, right, "main-0", 4000, header["sha256"])
    summary, cells = study.by_setting(header, left, right, "main-0", 5, 40)
    expected = 15 / 17
    assert summary["bma_tab"] == pytest.approx(expected)
    assert summary["lo"] == pytest.approx(expected)
    assert summary["hi"] == pytest.approx(expected)
    assert summary["mpm_oracle"] == pytest.approx(2)
    assert summary["exceed"] == 0 and summary["denominator"] == len(cells) == 144
    assert not summary["complete"] and summary["cases"] == 720
    assert all(c["bma_tab"] == pytest.approx(expected) and c["cases"] == 5 for c in cells)
    pooled = math.exp(sum(map(math.log, ratios["bma_tab"])) / len(left))
    assert pooled != pytest.approx(expected)
    row = {k: str(v) for k, v in summary.items()}
    paired = dict(row, group="all", measure="bma_tab", estimate=pooled)
    assert any("0.8824" in line for line in table9_panel([row], [paired]))
    with pytest.raises(ValueError, match="Unexpected Table 9"):
        table9_panel([dict(row, complete="True")], [paired])
    with pytest.raises(ValueError, match="Both methods"):
        study.by_setting(header, {}, right, "main-0", 5, 40)
    key = next(iter(left))
    left[key] = json.dumps(dict(json.loads(left[key]), rep=42)).encode()
    with pytest.raises(ValueError, match="Different prediction simulation"):
        study.by_setting(header, left, right, "main-0", 5, 40)


def test_each_fit_can_end_on_its_own_repeat_boundary(tmp_path):
    import csv

    budget = tmp_path / "budget"
    trajectory = tmp_path / "trajectory"
    folder = tmp_path / "check"
    out = tmp_path / "out"
    references = {}
    models = {"main-0": {}, "large": {}}
    for c in study.grid("prediction", 10):
        a, b = example(c.key)
        a.update(c.metadata(), mpm_rmse=4, crps=0.25)
        b.update(c.metadata())
        references[c.key] = (json.dumps(b) + "\n").encode()
        models["main-0"][c.key] = (json.dumps(a) + "\n").encode()
        if c.rep < 5:
            large = dict(a, method="large", model="b" * 16, step=6000)
            models["large"][c.key] = (json.dumps(large) + "\n").encode()
    for name, rows in [("tab_all", references), *models.items()]:
        if name == "tab_all":
            header = study.CONTROL_HEADER
            label = "control"
        else:
            header = dict(
                study=study.STUDY,
                method=name,
                device="mlx",
                precision="bf16",
                draws=64,
                packed=True,
                step=4000 if name == "main-0" else 6000,
                full_schedule=False,
                sha256=("a" if name == "main-0" else "b") * 64,
            )
            label = "adapted"
        study.put(budget, study.STUDY, name, header, {k: rows[k] for k in study.keys(1)})
        study.put(folder / label, study.STUDY, name, header, rows)
    study.dump(folder / "design.json", study.SPEC)
    results = study.evaluate(budget, trajectory, folder, out, draws=25)
    assert sorted(x["cases"] for x in results) == [144, 144, 720, 720, 1440]
    with (out / study.TABLE).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["model"], int(r["replicates"])) for r in rows] == [
        ("main-0", 1),
        ("large", 1),
        ("main-0", 5),
        ("large", 5),
        ("main-0", 10),
    ]
    assert all(r["complete"] == "False" and r["denominator"] == "144" for r in rows)
    # A legacy archive limited to five repeats must reject the tenth replicate.
    study.dump(folder / "design.json", study.ORIGINAL)
    with pytest.raises(ValueError, match="Unexpected key"):
        study.evaluate(budget, trajectory, folder, out, draws=25)
