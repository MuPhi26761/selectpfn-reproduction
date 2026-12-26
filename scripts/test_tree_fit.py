"""R integration check for tree selection with and without prediction queries."""

import json
from pathlib import Path

import numpy as np

from selectpfn.data import seed
from selectpfn.rmodels import RWorker


def check():
    results = []
    r = RWorker()
    try:
        for p in (20, 100, 500):
            rng = np.random.default_rng(seed("empty-tree", p))
            x, z = rng.normal(size=(100, p)), rng.normal(size=(8, p))
            y, yt = np.sin(x[:, 0]) + rng.normal(size=100), rng.normal(size=8)
            for method in ("bart", "dart"):
                init = seed("tree", p, method)
                kwargs = dict(burn=20, draws=40, trees=30)
                empty = r.fit(method, x, y, z[:0], yt[:0], init, **kwargs)
                held = r.fit(method, x, y, z, yt, init, **kwargs)
                for k in (1, 2, 3):
                    np.testing.assert_array_equal(empty[k], held[k])
                    assert empty[k].shape == (p,)
                for k in (4, 5):
                    assert empty[k].shape == (0,) and held[k].shape == (8,)
                results.append(
                    dict(
                        method=method,
                        p=p,
                        queries=[0, 8],
                        seed=str(init),
                        equal_fields=["ranking", "selected", "posterior_usage"],
                    )
                )
    finally:
        r.close()
    return results


if __name__ == "__main__":
    data = check()
    output = Path("output/verification/tree_queries.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n")
    print(len(data), "tree query checks passed")
