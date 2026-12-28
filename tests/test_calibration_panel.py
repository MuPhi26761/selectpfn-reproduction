import json

import pytest

from scripts import learning_curve
from scripts.bilan import calibration_sensitivity
from scripts.calibration_panel import MODEL_HASH, figure_rows, identity, latent_labels
from scripts.release_status import filehash


def test_figure_comparison_uses_the_underlying_probability_and_disjoint_bins():
    fixed = [dict(bin=i, n=20, x=i / 10 + 0.02, observed=i / 10, y=-0.02) for i in range(10)]
    reference = [
        dict(
            bin=i,
            n=10,
            active=i,
            model="main-0",
            observed=i / 10,
            mean_pip=i / 10 + 0.01,
            display_x=i / 10 + 0.004,
            gap=-0.01,
        )
        for i in range(10)
    ]
    rows = figure_rows(fixed, reference)
    assert rows[3]["paper_mean_pip"] == pytest.approx(0.31)
    assert rows[3]["difference"] == pytest.approx(-0.01)
    assert rows[3]["active"] == 6 and rows[3]["paper_active"] == 3
    with pytest.raises(ValueError, match="repeated"):
        figure_rows(fixed, reference[:9] + reference[:1])
    with pytest.raises(ValueError, match="counts"):
        figure_rows(fixed, [dict(reference[0], active=9)] + reference[1:])
    with pytest.raises(ValueError, match="Non-integral"):
        figure_rows([dict(fixed[0], observed=0.005)] + fixed[1:], reference)


@pytest.mark.parametrize(
    "count,snr,expected",
    [
        (0, 0, ("SNR=null", "family=null", "|S|=0")),
        (3, 0.9, ("SNR=<1", "family=gp", "|S|=1-3")),
        (4, 1, ("SNR=1-5", "family=gp", "|S|=4-10")),
        (10, 5, ("SNR=>=5", "family=gp", "|S|=4-10")),
        (11, 8, ("SNR=>=5", "family=gp", "|S|>=10")),
    ],
)
def test_latent_strata_boundaries(count, snr, expected):
    task = dict(active=list(range(count)), snr=snr, family="gp" if count else "null")
    assert latent_labels(task) == expected


def test_final_identity_binds_training_and_inference(monkeypatch):
    verified = dict(step=80000, weights="a" * 64, tasks=100, cells=12000, history=[{"step": 80000}])
    monkeypatch.setattr(learning_curve, "verified_model", lambda k: verified)
    spec = dict(
        method="main-0",
        study="calibration",
        step=80000,
        config=learning_curve.cfg_at(80000),
        sha256=verified["weights"],
        tasks=100,
        cells=12000,
        device="mlx",
        precision="bf16",
        full_schedule=True,
        history=verified["history"],
    )
    assert identity(spec, True) == (80000, verified["weights"])
    assert identity(spec, True, verified) == identity(spec, True)
    with pytest.raises(ValueError, match="Invalid training step"):
        identity(spec, True, dict(verified, step=60000))
    with pytest.raises(ValueError, match="intermediate"):
        identity(spec, False)
    older = dict(spec, sha256=MODEL_HASH, step=36662, full_schedule=False)
    assert identity(older, False) == (36662, MODEL_HASH)
    for changed in [older, dict(spec, step=79999), dict(spec, precision="fp32"), dict(spec, history=[])]:
        with pytest.raises(ValueError, match="Mixed model"):
            identity(changed, True)


def test_sensitivity_checks_provenance_and_recounts_robust_groups(tmp_path):
    root = tmp_path / "verification"
    (root / "panels").mkdir(parents=True)
    details = tmp_path / "report/details.json"
    details.parent.mkdir()
    details.write_text("{}")
    tables = {}
    for kind in (
        "calibration_strata",
        "calibration_latent",
        "calibration_bins",
        "calibration_ties",
        "reliability",
    ):
        path = root / "panels" / f"final_{kind}.csv"
        path.write_text(
            "group,max_over_ties\n" + "".join(f"{i},{0.05 if i < 9 else 0.06}\n" for i in range(10))
        )
        tables[path.name] = filehash(path)
    summary = dict(
        ece=0.005,
        deviation=0.042,
        auprc=0.7,
        within=10,
        pairs=168000,
        positives=7123,
        observable=10,
        robust_groups=9,
        max_over_ties=0.048,
    )
    proof = dict(
        checked_report=True,
        step=80000,
        model="a" * 64,
        tasks=10000,
        summary=summary,
        figure4=dict(
            paper_pairs=172000,
            paper_positives=7180,
            equal_width_ece=0.005,
            paper_equal_width_ece=0.006,
        ),
        details_sha256=filehash(details),
        tables_sha256=tables,
    )
    audit = root / "final_calibration.json"
    audit.write_text(json.dumps(proof))
    job = dict(step="80000", records="10000", sha256="a" * 64)
    values = "0,00500 | 0,04200 | 0,7000 | 10 / 10"
    assert "9 des" in calibration_sensitivity(tmp_path, job, values, tables)[1]
    with pytest.raises(ValueError, match="different run"):
        calibration_sensitivity(tmp_path, dict(job, records="1000"), values, tables)
    with pytest.raises(ValueError, match="disagree"):
        calibration_sensitivity(tmp_path, job, values.replace("0,7000", "0,7100"), tables)
    summary["robust_groups"] = 10
    audit.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="disagree"):
        calibration_sensitivity(tmp_path, job, values, tables)
    (root / "panels/final_calibration_bins.csv").write_text("wrong")
    with pytest.raises(ValueError, match="Unverified"):
        calibration_sensitivity(tmp_path, job, values, tables)
