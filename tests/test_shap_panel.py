import csv
import json

import pytest

from scripts import shap_panel as sp
from scripts.budget_panel import put


def build(root, count, *, model=False):
    rows = {}
    method = "main-0" if model else sp.METHOD
    header = dict(sp.HEADER)
    if model:
        header = dict(
            method=method, study="low", step=80000, sha256="d" * 64, config={"seed": 0}, full_schedule=True
        )
    for i, c in enumerate(sp.grid("low", 20)):
        if i >= count:
            break
        r = dict(c.metadata(), method=method, auprc=0.5, auroc=0.7, fingerprint=c.key)
        if model:
            r.update(model="d" * 16, step=80000, auprc=0.75 if i % 2 else 0.5)
        else:
            r.update(
                ensemble=8,
                backend="mlx",
                precision="fp32",
                method_seed=str(sp.seed(c.key, method) % (2**31 - 1)),
            )
        rows[c.key] = (json.dumps(r) + "\n").encode()
    put(root, sp.STUDY, method, header, rows)


@pytest.mark.parametrize("count,reps", [(48, 0), (95, 0), (96, 2), (143, 2), (960, 20)])
def test_complete_repeats_only(tmp_path, count, reps):
    base, live, dest = (tmp_path / d for d in ("base", "live", "dest"))
    build(base, 48)
    build(live, count)
    if count < 960:
        with (live / sp.RELATIVE).open("ab") as f:
            f.write(b'{"key":')
        with pytest.raises(ValueError, match="Unfinished"):
            sp.inspect(live)
    assert sp.primary_control(base, live, dest) == reps
    if not reps:
        assert not dest.exists()
        return
    assert len(sp.inspect(dest)) == reps * 48
    assert (dest / sp.RELATIVE).read_bytes().startswith((base / sp.RELATIVE).read_bytes())


@pytest.mark.parametrize(
    "change", [{"ensemble": 1}, {"rep": 2}, {"method_seed": "bad"}, {"packed_shap": True}, {"auprc": -1}]
)
def test_protocol_and_seed_checked_on_added_cases(tmp_path, change):
    build(tmp_path, 90)
    p = tmp_path / sp.RELATIVE
    lines = p.read_text().splitlines()
    lines[60] = json.dumps({**json.loads(lines[60]), **change})
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="protocol"):
        sp.inspect(tmp_path)


def test_changed_anchor_or_pairing_rejected(tmp_path):
    base, live, model = (tmp_path / d for d in ("base", "live", "model"))
    build(base, 48)
    build(live, 96)
    build(model, 96, model=True)
    p = live / sp.RELATIVE
    lines = p.read_text().splitlines()
    lines[1] = json.dumps({**json.loads(lines[1]), "fingerprint": "changed"})
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="changed"):
        sp.primary_control(base, live, tmp_path / "out")
    with pytest.raises(ValueError, match="Different input"):
        sp.compare(model, live)


def test_pair_check_against_both_tables(tmp_path):
    build(tmp_path, 96, model=True)
    build(tmp_path, 96)
    trial = sp.compare(tmp_path, tmp_path)
    assert trial["cases"] == 96
    assert (trial["wins"], trial["ties"], trial["losses"]) == (48, 48, 0)
    assert trial["estimate"] == 0.125
    summary = tmp_path / "report.csv"
    with summary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("table row metric statistic available expected measured".split())
        writer.writerow([3, "tab_shap", "auprc", "estimate", 96, 960, 0.5])
        writer.writerow([3, "tab_shap", "count", "estimate", 96, 960, 96])
        for metric, stat, key in (
            ("delta", "estimate", "estimate"),
            ("delta", "lo", "lo"),
            ("delta", "hi", "hi"),
            ("count", "estimate", "cases"),
            ("p", "estimate", "wilcoxon_p"),
        ):
            writer.writerow([20, "main-0-vs-tab_shap", metric, stat, 96, 960, trial[key]])
    sp.verify_report(trial, summary)
    with pytest.raises(ValueError, match="Different SHAP"):
        sp.verify_report(dict(trial, hi=trial["hi"] + 0.1), summary)


def test_preflight_leaves_anchor_alone(tmp_path):
    build(tmp_path, 48)
    live = tmp_path / "live"
    before = (tmp_path / sp.RELATIVE).read_bytes()
    sp.extend(2, 0, initial=tmp_path, live=live)
    assert not live.exists()
    assert before == (tmp_path / sp.RELATIVE).read_bytes()


def test_resume_preserves_original_and_skips_completed_cases(tmp_path, monkeypatch):
    from selectpfn import bench

    original, live, source = (tmp_path / d for d in ("base", "live", "source"))
    build(original, 48)
    build(source, 96)
    all_rows = list(sp.inspect(source).values())
    starts = []

    def run(study, method, *, reps, root, minutes):
        assert (study, method, reps, root, minutes) == ("low", "tab_shap", 2, live, 3)
        done = sp.inspect(root)
        starts.append(len(done))
        with (root / sp.RELATIVE).open("ab") as f:
            f.writelines(all_rows[len(done) : len(done) + 32])

    monkeypatch.setattr(bench, "run", run)
    monkeypatch.setenv("TAB_DEVICE", "mlx")
    for k in ("TAB_PACKED_SHAP", "MLX_ENABLE_TF32", "TAB_CHUNK_CELLS", "TAB_ENSEMBLE", "TAB_METAL_PRECISION"):
        monkeypatch.delenv(k, raising=False)
    for _ in range(3):
        sp.extend(2, 3, initial=original, live=live)
    assert starts == [48, 80]
    assert sp.inspect(live) == sp.inspect(source)
    assert list(sp.inspect(original).values()) == all_rows[:48]
    monkeypatch.setenv("TAB_PACKED_SHAP", "1")
    with pytest.raises(ValueError, match="original precision"):
        sp.extend(3, 3, initial=original, live=live)


def test_bilan_keeps_the_first_repeat_separate():
    from scripts.bilan import shap_extension

    rows = [
        dict(
            table=20,
            row="main-0-vs-tab_shap",
            metric="delta",
            statistic=k,
            available=48,
            expected=960,
            published=0.09,
            measured=v,
        )
        for k, v in (("estimate", 0.051), ("lo", 0.046), ("hi", 0.055))
    ]
    assert shap_extension(rows) == []
    for r in rows:
        r["available"] = 96
    prose = "\n".join(shap_extension(rows))
    assert "96 of 960 datasets" in prose and "0.0510" in prose and "2 repetitions" in prose
    with pytest.raises(ValueError, match="interval"):
        shap_extension(rows[:2])
    with pytest.raises(ValueError, match="balanced"):
        shap_extension([dict(row, available=97) for row in rows])
