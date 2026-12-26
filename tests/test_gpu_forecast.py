import pytest

from scripts.gpu_forecast import BOUNDARY, END, START, project


def pairs():
    return [
        dict(step=s, seconds=t, round=r)
        for s, t in [(START + 1, 2.0), (BOUNDARY, 2.0), (END, 3.0)]
        for r in (0, 1)
    ]


def test_phase_limits_and_adaptation():
    first = [(START, 100)]
    x = project(pairs(), first, 1.0, 2.73)
    assert x["phase2_s"] == 1.0 and x["phase3_s"] == 1.5
    assert x["training_hours"] == ((BOUNDARY - START) + 1.5 * (END - BOUNDARY)) / 3600
    assert x["buffered_units"] > x["training_units"]
    next_run = first + [(START + 120, 340)]
    y = project(pairs(), next_run, 1.0, 2.73)
    assert y["phase2_s"] == 2 and y["phase3_s"] == 3
    third = next_run + [(BOUNDARY, 11000), (BOUNDARY + 100, 11120)]
    assert project(pairs(), third, 1.0, 2.73)["phase3_s"] == 1.2
    z = project(pairs(), third + [(END, 42000)], 1.0, 2.73)
    assert z["remaining"] == z["training_hours"] == z["buffered_units"] == 0


def test_damaged_meters_and_order():
    first = [(START, 100)]
    for rows in [[], [(START + 1, 100)], first + [(START + 10, 90)], first + [(END + 1, 110)]]:
        with pytest.raises(ValueError):
            project(pairs(), rows, 1.0, 2.73)
    for r in [pairs()[:-1], pairs() + pairs()[:1]]:
        with pytest.raises(ValueError):
            project(r, first, 1.0, 2.73)
