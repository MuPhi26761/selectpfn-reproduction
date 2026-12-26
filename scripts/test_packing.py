"""Verify equal-size vs zero-padded prediction minibatches at frozen parameters."""

import argparse
import time
from pathlib import Path

import numpy as np

from selectpfn.evaluate import gp_row
from selectpfn.inference import Predictor
from selectpfn.report import dump


def check(path, device, precision, draws=64, count=10):
    net = Predictor(path, device, precision)
    values = []
    # Interleave order to balance shared GPU and initialization cost.
    for i in [-1, *range(count)]:
        row = {}
        for packed in (True, False) if i % 2 else (False, True):
            net.packed = packed
            t0 = time.perf_counter()
            trial = gp_row(net, 100002 + i, draws)
            row[packed] = time.perf_counter() - t0, trial
        if i < 0:
            continue
        a, b = row[False][1], row[True][1]
        assert a["pip"] == b["pip"] and a["mask"] == b["mask"]
        err = np.array(b["log_pred"]) - np.array(a["log_pred"])
        values.append(
            dict(
                case=i,
                n=a["n"],
                p=a["p"],
                unpacked=row[False][0],
                packed=row[True][0],
                max_abs_logpdf=float(np.max(abs(err))),
                mae_logpdf=float(np.mean(abs(err))),
                change_nll=float(-err.mean()),
            )
        )
        print(i, values[-1], flush=True)
    stats = dict(
        device=device,
        precision=precision,
        step=net.meta["step"],
        draws=draws,
        cases=count,
        seconds_equal=sum(v["unpacked"] for v in values),
        seconds_packed=sum(v["packed"] for v in values),
        maximum_log_pdf_error=max(v["max_abs_logpdf"] for v in values),
        mean_log_pdf_error=float(np.mean([v["mae_logpdf"] for v in values])),
        average_nll_change=float(np.mean([v["change_nll"] for v in values])),
    )
    print(stats, flush=True)
    dump(
        Path(f"output/verification/packing_{device}_{precision}.json"),
        dict(summary=stats, observations=values),
    )
    if precision == "fp32":
        assert stats["maximum_log_pdf_error"] < 0.0005
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--draws", type=int, default=64)
    a = p.parse_args()
    for precision in a.precision.split(","):
        check(a.checkpoint, a.device, precision, a.draws, a.count)
