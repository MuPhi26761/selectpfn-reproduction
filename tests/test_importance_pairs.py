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
