"""Check prediction batching against eight saved main-0 cases on MLX.

The time measurements describe one alternating pass under the current system load.
The comparison never writes to a training or prediction directory.
"""

import hashlib
import json
import time
from pathlib import Path

from scripts.fast_eval import faster_draws
from selectpfn.data import DEFAULT_TEST, dataset, grid
from selectpfn.evaluate import state_hash
from selectpfn.inference import Predictor


def comparable(o):
    return {
        k: v
        for k, v in o.items()
        if not k.endswith("seconds") and k not in {"selection_reuse", "reuse", "step", "method", "model"}
    }


def audit():
    rows = {
        a["key"]: a
        for a in map(
            json.loads,
            Path("runs/trajectory/step-48067/results/support_predict/main-0.jsonl")
            .read_text()
            .splitlines(),
        )
    }
    plan = [
        ("C", 100, 500, 0.0, 5),
        ("D", 100, 200, 0.5, 1),
        ("C", 300, 500, 0.5, 1),
        ("D", 300, 500, 0.0, 5),
        ("C", 800, 200, 0.5, 5),
        ("D", 800, 500, 0.0, 1),
        ("L", 800, 500, 0.5, 5),
        ("L10", 300, 200, 0.0, 1),
    ]
    all_cases = {(c.design, c.n, c.p, c.rho, c.snr): c for c in grid("support", 1)}
    net = Predictor(
        Path("runs/colab/main-0-paper-48067/paper/checkpoints/main-0/latest.pt"), "mlx", "bf16", 60000, True
    )
    weights = state_hash(net.net)
    result = []
    with faster_draws():
        for i, spec in enumerate(plan):
            c = all_cases[spec]
            data = dataset(c, m=DEFAULT_TEST)
            old = rows[c.key]
            if (
                data.fingerprint() != old["fingerprint"]
                or data.test_fingerprint() != old["test_fingerprint"]
                or old["model"] != weights[:16]
                or old["draws"] != 64
                or old["step"] != 48067
            ):
                raise ValueError(f"Different simulated data for {c.key}")
            measured = {}
            for chunk in [60000, 200000] if not i % 2 else [200000, 60000]:
                net.max_cells = chunk
                p = time.perf_counter()
                z = net.measure(data, with_prediction=True, draws=64, selection=old)
                measured[chunk] = (comparable(z), time.perf_counter() - p)
            a, t = measured[60000]
            b, u = measured[200000]
            base = comparable(old)
            if a != base:
                raise ValueError(f"Original measurements did not repeat for {c.key}")
            result.append(
                dict(
                    key=c.key,
                    base=t,
                    larger=u,
                    exact=a == b,
                    differences=[k for k in a if a[k] != b[k]],
                    identity=hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest(),
                )
            )
    proof = dict(
        trials=result,
        identical=all(r["exact"] for r in result),
        seconds60=sum(r["base"] for r in result),
        seconds200=sum(r["larger"] for r in result),
    )
    meta = json.loads(
        Path("runs/trajectory/step-48067/results/support_predict/main-0.meta.json").read_bytes()
    )
    if not (
        meta["precision"] == "bf16"
        and meta["step"] == 48067
        and meta["packed"]
        and meta["draws"] == 64
        and meta["sha256"] == weights
    ):
        raise ValueError("Check evaluation metadata")
    proof.update(
        initial=60000,
        alternative=200000,
        chosen=60000,
        source=meta["sha256"],
        step=meta["step"],
        draws=64,
        precision="bf16",
        device="mlx",
        packed=True,
        selection_reused=True,
        all_initial_values_repeated=True,
    )
    return proof


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
