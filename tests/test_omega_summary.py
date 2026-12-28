"""Artificial data exercise report alignment without evaluating any trained network."""

from __future__ import annotations

import json

import pytest

from scripts import omega_summary as summary
from scripts.bilan import comparison_compact
from scripts.release_status import filehash
from selectpfn.report import write_csv


def snapshot(out, names, error=None):
    panels = out / "verification/panels"
    panels.mkdir(parents=True)
    paired = []
    reports = []
    for folder, step in [(summary.SHORT, 2000), (summary.LONG, 40000)]:
        conditions, rows = [], []
        for i, name in enumerate(names):
            old, new = f"{2 * i:064x}", f"{2 * i + 1:064x}"
            short = step == 2000
            for metric, cases in summary.METRICS.items():
                a, b = (0.25, 0.375) if metric == "auprc" else (0.0, 0.125)
                if short:
                    paired.append(
                        dict(
                            model=name,
                            weights_2000=old,
                            weights_40000=new,
                            metric=metric,
                            cases=cases,
                            initial=a,
                            extended=b,
                            estimate=b - a,
                            lo=0.1,
                            hi=0.15,
                        )
                    )
                rows.append(
                    dict(
                        table=6,
                        row=name,
                        metric=metric,
                        statistic="estimate",
                        published="0.5",
                        measured=a if short else b,
                        available=cases,
                        expected=cases,
                        reduced=True,
                    )
                )
            for metric in ("t50_34", "t50_12"):
                rows.append(
                    dict(
                        rows[-1],
                        metric=metric,
                        measured="not reached",
                        published="<56",
                        available=3000,
                        expected=3000,
                    )
                )
            for n, snr in summary.CONDITIONS:
                conditions.append(
                    dict(
                        model=name,
                        model_sha256=old if short else new,
                        n=n,
                        snr=snr,
                        cases=100,
                        steps=step,
                        slots=200,
                        full_schedule=False,
                        none=100 if short else 77,
                        one=0 if short else 21,
                        both=0 if short else 2,
                        hits=0 if short else 25,
                        detection=0 if short else 0.125,
                        mean_probability=0.25,
                        max_probability=0.5 if short else 0.75,
                    )
                )
        if folder == summary.LONG and error:
            error(paired, conditions, rows)
        root = out / folder
        root.mkdir()
        write_csv(root / "omega_conditions.csv", conditions)
        write_csv(root / "comparison.csv", rows)
        reports.append(
            dict(report="output/" + folder, report_sha256={f.name: filehash(f) for f in root.iterdir()})
        )
    file = panels / summary.PAIRED_FILE
    write_csv(file, paired)
    manifest = dict(panels=dict(files={file.name: filehash(file)}), secondary=reports)
    (panels.parent / "record_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_only_verified_pairs_and_fixed_order(tmp_path):
    empty = dict(panels=dict(files={}), secondary=[])
    assert comparison_compact(tmp_path, empty) == []
    manifest = snapshot(tmp_path, reversed_names := summary.ORDER[1::-1])
    results = summary.duration_result(tmp_path, manifest)
    assert results[0] == list(reversed_names[::-1])
    text = "\n".join(comparison_compact(tmp_path, manifest))
    assert "2 variantes sur 9" in text
    assert "0,1250 [0,1000 à 0,1500]" in text
    assert "0,125 / 0,5" in text
    (tmp_path / "extended/comparison.csv").write_text("wrong")
    with pytest.raises(ValueError, match="Unverified"):
        comparison_compact(tmp_path, manifest)
    with pytest.raises(ValueError, match="Missing paired"):
        comparison_compact(tmp_path, dict(manifest, panels=empty["panels"]))


@pytest.mark.parametrize(
    "damage",
    [
        lambda pairs, cells, rows: pairs[0].update(estimate=0.3),
        lambda pairs, cells, rows: pairs[0].update(lo=1.5),
        lambda pairs, cells, rows: pairs[1].update(weights_40000="f" * 64),
        lambda pairs, cells, rows: cells[0].update(one=0),
        lambda pairs, cells, rows: rows[1].update(measured=0.4),
        lambda pairs, cells, rows: rows.append(rows[-1]),
        lambda pairs, cells, rows: pairs.pop(),
    ],
)
def test_unpaired_or_miscounted_trials(tmp_path, damage):
    manifest = snapshot(tmp_path, summary.ORDER[:1], damage)
    with pytest.raises(ValueError):
        comparison_compact(tmp_path, manifest)
