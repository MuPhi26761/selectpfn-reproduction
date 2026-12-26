import pytest

from scripts.bilan import real_data


def panels():
    rows, values = [], {}
    for model in ("main-0", "large"):
        for study, table, count, metrics in [
            ("known", "12", 1400, ("auprc", "fdp")),
            ("response", "13", 350, ("null_share", "tab_ratio")),
        ]:
            for metric in metrics:
                rows.append(
                    dict(study=study, method=model, metric=metric, initial_cases=count // 5,
                         full_cases=count, initial=0.5, full=0.54)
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
    assert sum("280 → 1 400" in line for line in data) == 4
    assert sum("70 → 350" in line for line in data) == 4
    small = real_data(rows[:2], values)
    assert not any("| Grand |" in line for line in small)
    assert sum("| 0,5000 | 0,5400 | 0,514 |" in line for line in small) == 2


@pytest.mark.parametrize("key", ["initial_cases", "full_cases", "initial"])
def test_openml_summary_rejects_inconsistent_panels(key):
    rows, values = panels()
    rows[-1][key] = 0
    with pytest.raises(ValueError, match="panel mismatch"):
        real_data(rows, values)
