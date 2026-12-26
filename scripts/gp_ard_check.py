"""Independent scikit-learn check of the primary GP-ARD fit on a prespecified panel.

The comparator uses the fitted kernel parameters, not the held-out outcomes.
Intercept the optimizer only to observe finite checkpoints of the actual
objective and gradient, then pass the original objective to SciPy unchanged.
"""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from selectpfn import baselines
from selectpfn.bench import parts
from selectpfn.prior import Prior, task_at
from selectpfn.report import dump


def check_task(index, archived=None):
    task = task_at(index, prior=Prior("gp"), study="exact")
    n = task.n
    x, test = task.x[:n], task.x[n:]
    y, held = np.split(task.info["y_raw"], [n])
    p = x.shape[1]
    observed = []

    def record(fun, initial, **kwargs):
        result = minimize(fun, initial, **kwargs)
        for label, theta in (
            ("initial", initial),
            ("interior", initial + np.linspace(-0.25, 0.25, p + 2)),
            ("fit", result.x),
        ):
            value, grad = fun(theta)
            observed.append((label, theta.copy(), value, grad))
        return result

    metrics = {}
    with patch.object(baselines, "minimize", record):
        ell, mu, var = baselines.gp_ard(x, y, test, diagnostics=metrics)
    checks = []
    for label, theta, loss, grad in observed:
        length = np.exp(theta[:-2])
        signal, noise = np.exp(theta[-2:])
        kernel = ConstantKernel(signal) * RBF(length) + WhiteKernel(noise)
        gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0, optimizer=None, normalize_y=False)
        gp.fit(x, y)
        ll, deriv = gp.log_marginal_likelihood(gp.kernel_.theta, eval_gradient=True)
        their_grad = -np.r_[deriv[1 : 1 + p], deriv[0], deriv[-1]]
        np.testing.assert_allclose(grad, their_grad, atol=2e-7, rtol=2e-7)
        np.testing.assert_allclose(loss, -ll, atol=2e-8, rtol=1e-10)
        checks.append(
            dict(point=label, loss_abs=abs(loss + ll), grad_abs=float(np.max(abs(grad - their_grad))))
        )
    np.testing.assert_allclose(length, ell, rtol=1e-14)
    mean, std = gp.predict(test, return_std=True)
    ll = -0.5 * (np.log(2 * np.pi * std**2) + ((held - mean) / std) ** 2)
    if archived is not None:
        if archived["mask"] != (length < 5).tolist():
            raise ValueError(f"Different selection at task {index}")
        recorded = np.asarray(archived["log_pred"])
    else:
        recorded = -0.5 * (np.log(2 * np.pi * var) + (held - mu) ** 2 / var)
    np.testing.assert_allclose(mean, mu, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(std**2, var, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(ll, recorded, rtol=1e-7, atol=1e-7)
    return dict(
        i=index,
        n=n,
        p=p,
        queries=len(test),
        iterations=metrics["iterations"],
        converged=metrics["converged"],
        checkpoints=checks,
        mean_abs=float(np.max(abs(mean - mu))),
        variance_abs=float(np.max(abs(std**2 - var))),
        log_density_abs=float(np.max(abs(ll - recorded))),
    )


def main():
    out = Path("output/verification")
    panel = json.loads((out / "gp_spectral.json").read_text())["cases"]
    ref = {int(r["key"]): r for r in parts(Path("results/numerics/gpard.jsonl"))}
    cases = [check_task(v["i"], ref[v["i"]]) for v in panel]
    metrics = {
        name: max(r[name] for r in cases) for name in ("mean_abs", "variance_abs", "log_density_abs")
    }
    metrics.update(
        {k: max(a[k] for r in cases for a in r["checkpoints"]) for k in ("loss_abs", "grad_abs")}
    )
    result = dict(
        tasks=len(cases),
        optimizer_points=sum(len(v["checkpoints"]) for v in cases),
        queries=sum(v["queries"] for v in cases),
        max_abs=metrics,
        archived_sets_match=True,
    )
    dump(out / "gp_ard_check.json", dict(summary=result, cases=cases))
    print(result, flush=True)


if __name__ == "__main__":
    main()
