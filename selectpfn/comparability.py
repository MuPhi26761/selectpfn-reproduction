"""Verify isolated ten-decimal rounding discrepancies without changing any input or result.

A witness recomputes both actual digests of the rounded arrays. The only candidate
differences allowed are adjacent decimal bins at a local half-step. No association
scores or benchmark target values enter this calculation.
"""

from __future__ import annotations

import hashlib
import itertools
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np

from selectpfn.data import DEFAULT_TEST, Case, dataset

SCALE = 10**10
_PAIRED_PROOFS = ContextVar("verified_dataset_roundoff", default=None)


@contextmanager
def collect_witnesses(enabled):
    """Keep the default bitwise check outside the requested cross-platform report."""
    proofs = {} if enabled else None
    token = _PAIRED_PROOFS.set(proofs)
    try:
        yield proofs
    finally:
        _PAIRED_PROOFS.reset(token)


def paired_equal(key, first, second, *, test=False):
    return equivalent(key, first, second, _PAIRED_PROOFS.get(), test=test)


def decode(key):
    source, design, n, p, rho, snr, rep = key.split("/")[:7]
    c = Case(design, int(n), int(p), float(rho), int(snr), int(rep), source)
    if key not in (c.key, c.key + "/exact", c.key + "/second"):
        raise ValueError(f"Bad case key {key}")
    return c


def boundary_inputs(raw):
    ordered = []
    offset = 0
    for name, a in raw:
        v = np.asarray(a).ravel()
        if name != "active":
            scaled = v * SCALE
            err = np.abs(scaled - np.floor(scaled) - 0.5) / SCALE
            for j in np.flatnonzero(err <= 5e-14):
                current = np.rint(scaled[j])
                other = 2 * np.floor(scaled[j]) + 1 - current
                if other == 0:
                    other = np.copysign(other, scaled[j])
                ordered.append(
                    dict(
                        distance=float(err[j]),
                        field=name,
                        position=list(map(int, np.unravel_index(j, a.shape))),
                        offset=offset + int(j),
                        before=float(current / SCALE),
                        after=float(other / SCALE),
                    )
                )
        offset += len(v)
    return sorted(ordered, key=lambda x: x["distance"])


@lru_cache(maxsize=2048)
def witness(key, left, right, test=False):
    """Return a positive proof for a pair of different rounded datasets, or None."""
    case = decode(key)
    data = dataset(case, m=DEFAULT_TEST if test or case.design == "Y" else 0)
    local = data.test_fingerprint() if test else data.fingerprint()
    if left == right or local not in {left, right}:
        return None
    target = right if left == local else left
    raw = (
        [("test", data.test), ("ytest", data.ytest)]
        if test
        else [("X", data.X), ("y", data.y), ("active", data.active)]
    )
    start = hashlib.sha256(case.key.encode())
    values = np.concatenate([np.round(a, 10).ravel() for _, a in raw]).astype("<f8")
    head = start.copy()
    head.update(values)
    if head.hexdigest()[:24] != local:
        raise AssertionError("Training hash implementation differs")
    boundary = boundary_inputs(raw)
    for count, limit in [(1, 200), (2, 20), (3, 10)]:
        for changes in itertools.combinations(boundary[:limit], count):
            for item in changes:
                values[item["offset"]] = item["after"]
            alt = start.copy()
            alt.update(values)
            for item in changes:
                values[item["offset"]] = item["before"]
            if alt.hexdigest()[:24] == target:
                return dict(
                    key=case.key,
                    split="test" if test else "train",
                    seed=str(case.rng_seed),
                    local=local,
                    remote=target,
                    entries=len(values),
                    largest_rounded_change=max(abs(v["after"] - v["before"]) for v in changes),
                    changes=list(changes),
                )
    return None


def equivalent(key, first, second, proofs=None, *, test=False):
    """Exact digests by default. Allow audited adjacent-bin witnesses only on request."""
    if not first or not second:
        return False
    if first == second:
        return True
    if proofs is None:
        return False
    case = decode(key)
    a, b = sorted((first, second))
    evidence = witness(case.key, a, b, test)
    if evidence is None:
        return False
    proofs[(case.key, bool(test), a, b)] = evidence
    return True


def evidence_list(proofs):
    if not proofs:
        return []
    return [proofs[key] for key in sorted(proofs)]
