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
