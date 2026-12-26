"""Persistent R subprocess, scoped to one worker. No R objects cross into Python."""

import atexit
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from .data import seed, standardize
from .scoring import score


class RWorker:
    def __init__(self):
        exe = shutil.which("Rscript") or (
            Path(".r/bin/Rscript").resolve() if Path(".r/bin/Rscript").exists() else None
        )
        if not exe:
            raise ImportError("Rscript missing. Install R with BART, glmnet and ncvreg.")
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.proc = subprocess.Popen(
            [exe, "--vanilla", str(Path(__file__).with_name("fit.R")), str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
        self.tmp.cleanup()

    def fit(self, method, x, y, test, yt, s, *, burn=100, draws=1000, trees=200):
        n, p = x.shape
        m = len(test)
        assert len(y) == n and len(yt) == m and test.shape == (m, p)
        with (self.path / "in.bin").open("wb") as w:
            for a in (x, y, test, yt):
                np.asarray(a, dtype="<f8").T.tofile(w)
        self.proc.stdin.write(f"{method} {n} {p} {m} {s % 2147483647} {burn} {draws} {trees}\n")
        self.proc.stdin.flush()
        tail = deque(maxlen=12)
        for line in self.proc.stdout:
            line = line.strip()
            if line == "__SUCCESS__":
                break
            tail.append(line)
            if line.startswith("__FAIL__"):
                raise RuntimeError("\n".join(tail))
        else:
            raise RuntimeError("R worker stopped\n" + "\n".join(tail))
        arr = np.fromfile(self.path / "out.bin", dtype="<f8")
        if len(arr) != 1 + 3 * p + 2 * m or not np.isfinite(arr).all():
            raise ValueError(f"Bad result from {method}: {list(tail)}")
        return (
            arr[0],
            arr[1 : p + 1],
            arr[p + 1 : 2 * p + 1].astype(bool),
            arr[2 * p + 1 : 3 * p + 1],
            arr[3 * p + 1 : 3 * p + 1 + m],
            arr[3 * p + 1 + m :],
        )


_worker = None


def worker():
    global _worker
    if _worker is None or _worker.proc.poll() is not None:
        _worker = RWorker()
    return _worker


def r_score(data, method, **options):
    n = data.case.n
    x = standardize(np.vstack((data.X, data.test)), n)
    s = seed(data.case.key, method if method in ("bart", "dart") else "folds")
    sec, z, k, pip, pred, lp = worker().fit(method, x[:n], data.y, x[n:], data.ytest, s, **options)
    return score(data, z, k, pred if len(pred) else None, seconds=float(sec), method_seed=str(s))
