from selectpfn.checklist import job_inventory, job_summary, training_plan


def test_registry_mapping():
    rows = list(job_inventory({}))
    assert len(rows) == len(set((r["study"], r["method"]) for r in rows)) == 90
    assert {r["method"]: r["required_step"] for r in rows if r["study"] == "gp"} == {
        "gp-25k": 25000,
        "gp-100k": 100000,
        "gp-large": 80000,
    }
    assert job_summary(rows)["required_records"] == 510498
    jobs = list(training_plan())
    assert len(jobs) == 17 and sum(r["steps"] for r in jobs) == 1040000
    assert all(r["cli_for_one_hour_segment"].startswith("python -m scripts.colab_segment ") for r in jobs)


def test_partial_and_reduced_counts():
    status = {
        ("main", "main-0"): dict(records=100, reduced=False, step=80000, full_schedule=True),
        ("low", "main-0"): dict(records=2400, reduced=True, step=4000, full_schedule=False),
        ("numerics", "openml"): dict(records=4),
        ("gp", "gp-25k"): dict(records=2000, reduced=False, step=1250, full_schedule=True),
    }
    rows = list(job_inventory(status))
    summary = job_summary(rows)
    assert summary["remaining_at_paper_scale"] == summary["required_records"] - 104
    assert summary["grids_by_status"] == dict(complete=1, reduced=2, partial=1, missing=86)
