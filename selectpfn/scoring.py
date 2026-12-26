"""Per-dataset measurements. No published answers are read here."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def rmse(a, b):
    if np.shape(a) != np.shape(b) or len(a) == 0:
        raise ValueError("Expected paired test observations")
    return float(np.mean((np.array(a) - b) ** 2) ** 0.5)


def score(data, scores, chosen=None, pred=None, **extras):
    c = data.case
    p = len(data.truth)
    out = {**c.metadata(), "columns": p, "fingerprint": data.fingerprint(), **extras}
    if pred is not None and len(data.test):
        out["test_fingerprint"] = data.test_fingerprint()
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape != (p,) or not np.isfinite(scores).all():
            raise ValueError("Invalid feature scores")
        if data.null_start is None:
            out.update(
                auprc=float(average_precision_score(data.truth, scores)),
                auroc=float(roc_auc_score(data.truth, scores)),
            )
    if chosen is not None:
        chosen = np.asarray(chosen, bool)
        if chosen.shape != (p,):
            raise ValueError(chosen.shape)
        num = int(chosen.sum())
        out.update(selected=num, indices=np.flatnonzero(chosen).tolist())
        if data.null_start is not None:
            fp = int(chosen[data.null_start :].sum())
            out.update(nulls=fp, null_share=fp / max(1, num))
        else:
            fp = int((chosen & ~data.truth).sum())
            tp = num - fp
            out.update(
                tpr=tp / len(data.active),
                fdp=fp / max(1, num),
                exact=int(np.array_equal(chosen, data.truth)),
                fnr=1.0 - tp / len(data.active),
                fpr=fp / (p - len(data.active)),
                active=data.active.tolist(),
            )
            if c.design == "C":
                hits = chosen[data.active].astype(float)
                out.update(
                    hit12=float(hits[:2].mean()),
                    hit34=float(hits[2:4].mean()),
                    hit3=float(hits[2]),
                    hit4=float(hits[3]),
                    hit5=float(hits[4]),
                )
    if pred is not None:
        err = rmse(data.ytest, pred)
        out["rmse"] = err
        if data.null_start is None:
            out["ratio_noise"] = err / data.sigma
    return out
