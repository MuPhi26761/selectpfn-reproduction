"""TabPFN v2, using the public regression checkpoint with optional context caching."""

from __future__ import annotations

import os

import numpy as np

from .resources import checkpoint
from .scoring import rmse, score


def regressor(s, repeated=False):
    from tabpfn import TabPFNRegressor

    device = os.getenv("TAB_DEVICE", "auto")
    return TabPFNRegressor(
        model_path=str(checkpoint("tab")),
        device="cpu" if device == "mlx" else device,
        n_estimators=int(os.getenv("TAB_ENSEMBLE", "8")),
        n_jobs=1,
        random_state=s,
        fit_mode="fit_with_cache" if repeated else "fit_preprocessors",
        memory_saving_mode="auto",
    )


def predictions(model, x):
    cap = max(1, int(os.environ.get("TAB_CHUNK_CELLS", "60000")) // x.shape[1])
    out = []
    for j in range(0, len(x), cap):
        out.append(np.asarray(model.predict(x[j : j + cap])).ravel())
    return np.concatenate(out)


def permutation(model, x, y, rng):
    # Increase in validation MSE, one independent row permutation per predictor.
    n, p = x.shape
    base = np.mean((predictions(model, x) - y) ** 2)
    result = np.empty(p)
    width = max(1, int(os.environ.get("TAB_CHUNK_CELLS", "60000")) // (n * p))
    for j in range(0, p, width):
        use = list(range(j, min(j + width, p)))
        copies = np.broadcast_to(x, (len(use), n, p)).copy()
        for i, k in enumerate(use):
            copies[i, :, k] = rng.permutation(x[:, k])
        pred = predictions(model, copies.reshape(-1, p)).reshape(-1, n)
        result[use] = ((pred - y[None]) ** 2).mean(1) - base
    return result


def permutation_shap(model, background, explain, rng):
    """One forward and reverse path (2p+1 model values per explained row).
    Each coalition is marginalized over all 20 background observations.
    """
    p = explain.shape[1]
    result = []
    for row in explain:
        order = rng.permutation(p)
        chains = np.broadcast_to(background, (2 * p + 1, *background.shape)).copy()
        for step, j in enumerate(order):
            chains[step + 1 : p + step + 1, :, j] = row[j]
        values = predictions(model, chains.reshape(-1, p)).reshape(2 * p + 1, -1).mean(1)
        shap = np.empty(p)
        shap[order] = (np.diff(values[: p + 1]) - np.diff(values[p:])) * 0.5
        result.append(shap)
    return np.mean(np.abs(result), 0)


def tabular(data, method, s, **options):
    if os.getenv("TAB_DEVICE") == "mlx":
        from .tab_metal import accelerated

        with accelerated():
            return _tabular(data, method, s, **options)
    return _tabular(data, method, s, **options)


def _tabular(data, method, s, **options):
    X, y = data.X, data.y
    rng = np.random.default_rng(s)
    ens = int(os.getenv("TAB_ENSEMBLE", "8"))
    extra = {"ensemble": ens, "method_seed": str(s)}
    if os.getenv("TAB_DEVICE") == "mlx":
        extra.update(backend="mlx", precision=os.getenv("TAB_METAL_PRECISION", "fp32"))
    if method == "tab_all":
        model = regressor(s).fit(X, y)
        pred = predictions(model, data.test)
        if data.null_start is None:
            cols = data.active
            oracle = regressor(s).fit(X[:, cols], y)
            extra["oracle_rmse"] = rmse(data.ytest, predictions(oracle, data.test[:, cols]))
        return score(data, None, pred=pred, **extra)
    if method == "tab_perm":
        idx = rng.permutation(len(y))
        valid, train = np.split(idx, [int(np.ceil(len(y) * 0.30))])
        model = regressor(s, True).fit(X[train], y[train])
        z = permutation(model, X[valid], y[valid], rng)
    elif method == "tab_shap":
        model = regressor(s, True).fit(X, y)
        idx = rng.permutation(len(y))
        if os.getenv("TAB_PACKED_SHAP") == "1":
            from .tab_pack import packed_shap

            explain = packed_shap
            extra["packed_shap"] = True
        else:
            explain = permutation_shap
        z = explain(model, X[idx[:20]], X[idx[20:50]], rng)
    else:
        raise KeyError(method)
    return score(data, z, **extra)
