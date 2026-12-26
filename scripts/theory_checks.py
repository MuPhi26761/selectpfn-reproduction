"""Independent finite examples for the selection, regret and knockoff identities.

These calculations exercise mathematical claims. They are separate from the
original paper's experimental designs and never enter the comparison ledger.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, ndtr, rel_entr, xlogy

from selectpfn.knockoffs import difference, plus


def binary_kl(p, q):
    return rel_entr(p, q) + rel_entr(1 - p, 1 - q)


def finite_regression():
    """Sum over the full joint law, including a sign that must be inferred.

    Inputs are three independent fair signs. A mask has prior Bernoulli(0.3)
    on each coordinate. The mean is a latent sign times the product of active
    coordinates (empty product 1). Noise takes -1, 0, +1 with probabilities
    0.2, 0.6, 0.2 respectively. Observe two context rows.
    """
    x = np.array(list(itertools.product([-1, 1], repeat=3)))
    masks = np.array(list(itertools.product([False, True], repeat=3)))
    labels = np.repeat(masks, 2, axis=0)
    prior = np.prod(np.where(labels, 0.3, 0.7), axis=1) * np.tile([0.3, 0.7], 8)
    means = np.prod(np.where(labels[None], x[:, None], 1), axis=2) * np.tile([-1, 1], 8)
    y = np.arange(-2, 3)
    delta = abs(means[..., None] - y)
    lik = np.where(delta == 1, 0.2, np.where(delta == 0, 0.6, 0.0))
    assert np.allclose(lik.sum(-1), 1) and np.isclose(prior.sum(), 1)
    # P(X, y, mask, sign) for every possible observation of two rows.
    single = lik.transpose(0, 2, 1).reshape(40, 16) / 8
    joint = (single[:, None, :] * single[None, :, :] * prior[None, None, :]).reshape(-1, 16)
    mass = joint.sum(1)
    positive = mass > 0
    joint = joint[positive]
    mass = mass[positive]
    assert np.isclose(mass.sum(), 1)
    posterior = joint / mass[:, None]
    pi = np.clip(posterior @ labels, 0, 1)
    # A deliberately imperfect forecasting rule. It only uses a context statistic.
    q = expit(2.5 * (pi - 0.4) + np.array([0.3, -0.25, 0.4]))
    mpm = q > 0.5
    bayes = pi > 0.5
    wrong = mpm != bayes
    abserr = abs(q - pi)
    margin = abs(pi - 0.5)

    def avg(a):
        return float(mass @ np.mean(a, axis=1))

    direct_bce = float(
        np.einsum("dh,dhj->", joint, -np.where(labels[None], np.log(q)[:, None], np.log1p(-q)[:, None])) / 3
    )
    floor = avg(-xlogy(pi, pi) - xlogy(1 - pi, 1 - pi))
    gap = avg(binary_kl(pi, q))

    def hamming(actions):
        return float(np.sum(joint * np.mean(actions[:, None] != labels[None], axis=-1)))

    risk = hamming(mpm)
    best = hamming(bayes)
    exact = avg(2 * margin * wrong)
    chain = [exact, avg(2 * abserr * (abserr >= margin)), 2 * avg(abserr), math.sqrt(2 * gap)]
    assert np.all(np.diff(chain) >= -2.0e-14)
    assert np.all(margin[wrong] <= abserr[wrong] + 1e-14)
    assert abs(risk - best - exact) < 1.0e-13
    assert abs(direct_bce - floor - gap) < 1.0e-13
    assert avg(abserr**2) <= gap / 2 + 1.0e-13
    # Compare full posterior predictive to recomputation after discarding ALL
    # inactive columns. Aggregate over the remaining sign given the exact mask.
    baseline = np.einsum("dk,xky->dxy", posterior, lik)
    obs = np.array(list(itertools.product(range(40), repeat=2)))[positive]
    combined = np.zeros_like(baseline)
    conditional_error = 0.0
    assignments = 0
    for i, mask in enumerate(masks):
        restricted = x[:, mask]
        f = restricted.prod(axis=1)[:, None] * [-1, 1]
        eps = abs(y - f[..., None])
        probs = np.where(eps == 1, 0.2, np.where(eps == 0, 0.6, 0.0))
        weights = probs[obs // 5, :, obs % 5].prod(axis=1) * [0.3, 0.7]
        z = weights.sum(1)
        use = z > 0
        conditional = np.einsum("dk,xky->dxy", weights[use] / z[use, None], probs)
        u = posterior[:, 2 * i : 2 * i + 2]
        assigned = u.sum(1)
        assert np.array_equal(use, assigned > 0)
        ref = np.einsum("dk,xky->dxy", u[use] / assigned[use, None], lik[:, 2 * i : 2 * i + 2])
        conditional_error = max(conditional_error, float(abs(conditional - ref).max()))
        combined[use] += conditional * assigned[use, None, None]
        assignments += int(use.sum()) * len(x)
    mixture_error = float(abs(combined - baseline).max())
    assert max(conditional_error, mixture_error) < 1.0e-13
    return dict(
        observed_datasets=len(mass),
        latent_states=len(labels),
        restricted_predictions=assignments,
        conditional_error=conditional_error,
        posterior_mixture_error=mixture_error,
        selection_log_loss=direct_bce,
        entropy_floor=floor,
        expected_kl=gap,
        log_loss_identity_residual=abs(direct_bce - floor - gap),
        bayes_risk=best,
        forecast_risk=risk,
        regret=exact,
        regret_identity_residual=abs(risk - best - exact),
        twice_margin_restricted_mae=chain[1],
        twice_mae=chain[2],
        sqrt_twice_kl=chain[3],
        disagreement_probability=avg(wrong),
    )


def exhaustive_interleavings():
    # Order-sensitive fixed score. The swap proof does not assume equivariance.
    p = 3
    table = np.array([[1.0, -2.0, 1.0, -4.0, -2.0, 3.0], [4.0, 2.0, -3.0, -4.0, 9.0, 0.0]])
    positions = np.arange(2 * p)

    def score(data):
        return (0.11 * positions + np.roll(data[0], 1) + np.flip(data[1])).cumsum()

    orders = np.array(list(itertools.permutations(positions)))
    other = []
    for order in orders:
        other.append(difference(score(table[:, order]), np.argsort(order)))
    raw = np.array(other)
    count = 0
    for use in itertools.product([0, 1], repeat=p):
        j = (positions + p * np.tile(use, 2)) % (2 * p)
        signs = 1 - 2 * np.asarray(use)
        swapped = table[:, j]
        for k, order in enumerate(orders):
            compensated = j[order]
            assert np.array_equal(swapped[:, compensated], table[:, order])
            w = difference(score(swapped[:, compensated]), np.argsort(compensated))
            assert np.array_equal(w, signs * raw[k])
            count += 1
    # Fixed nonnull statistics and fixed magnitudes with ties. Average the
    # knockoff+ ratio over all independent fair signs of the nonzero nulls.
    mags = np.array([0.1, 0.2, 0.3, 0.3, 0.4, 0.5, 0.5, 0.6, 0.7, 0.8])
    signals = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.2, 1.3])
    levels = {}
    for alpha in (0.1, 0.2):
        fdp = []
        powers = []
        for signs in itertools.product([-1, 1], repeat=len(mags)):
            w = np.r_[mags * signs, 0.0, 0.0, signals]
            chosen = plus(w, alpha)
            fdp.append(chosen[: -len(signals)].sum() / max(1, chosen.sum()))
            powers.append(chosen[-len(signals) :].mean())
        levels[str(alpha)] = dict(
            fdr=float(np.mean(fdp)), power=float(np.mean(powers)), sign_vectors=len(fdp)
        )
        assert np.mean(fdp) <= alpha
    return dict(
        permutations=len(orders),
        pair_swaps=2**p,
        checked=count,
        exact=count,
        conditional_sign_experiments=levels,
    )


def threshold_examples():
    """Rademacher X, unit Gaussian errors, truth f(x)=x. Prior on 0 and c*x."""
    results = []
    for c in (1.0, 0.5, 1.75):
        lam = 1 - (c - 1) ** 2
        for L in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
            log_odds = L + np.log1p(-np.exp(-L))
            t50 = 2 * log_odds / lam
            rows = math.ceil(t50)

            def probability(n):
                return ndtr((0.5 * lam * n - log_odds) / (abs(c) * math.sqrt(n)))

            assert abs(probability(t50) - 0.5) < 2.0e-14
            assert probability(rows) >= 0.5 and probability(rows - 1) <= 0.5
            results.append(
                dict(
                    slope=c,
                    log_inverse_mass=L,
                    efficiency=lam,
                    continuous_crossing=float(t50),
                    first_integer_crossing=rows,
                    integer_ratio=rows / L,
                    limiting_ratio=2 / lam,
                )
            )
    return results


def average_case():
    """Check a concrete nontransfer construction with a Gaussian spike-and-slab."""
    result = []
    for n in (25, 100, 400, 1600, 6400, 25600, 102400):
        h = math.sqrt(math.log(n) / n)
        lo, hi = 1 - h, 1 + h
        # The sufficient statistic T=mean(X*Y) is normal conditional on theta.
        v0, v1 = 1 / n, 1 + 1 / n

        def density(t, v):
            return math.exp(-t * t / (2 * v)) / math.sqrt(2 * math.pi * v)

        def posterior(t):
            return expit((n * n * t * t / (n + 1) - math.log1p(n)) / 2)

        assert posterior(lo) > 0.5

        def prob(v):
            return ndtr(-lo / math.sqrt(v)) - ndtr(-hi / math.sqrt(v))

        pu = float(0.5 * (prob(v0) + prob(v1)))
        gap, err = quad(
            lambda t: 0.5 * (density(t, v0) + density(t, v1)) * binary_kl(posterior(t), 0.1),
            lo,
            hi,
            epsabs=1.0e-13,
        )
        fail = float(2 * ndtr(math.sqrt(math.log(n))) - 1.0)
        assert gap <= math.log(10) * pu + 2.0e-13 and err < 1.0e-11
        result.append(
            dict(
                n=n,
                radius=h,
                prior_disagreement=pu,
                fixed_truth_disagreement=fail,
                average_kl=gap,
                upper_bound=math.log(10) * pu,
            )
        )
    assert all(a["average_kl"] > b["average_kl"] for a, b in itertools.pairwise(result))
    return result


if __name__ == "__main__":
    out = dict(
        role="Finite examples for the mathematical arguments, excluded from the experimental comparison.",
        finite=finite_regression(),
        interleaving=exhaustive_interleavings(),
        detection=threshold_examples(),
        nontransfer=average_case(),
    )
    dest = Path("output/verification/theory.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Finite checks", out["finite"])
    print("Swap identities", out["interleaving"])
    print("Constructed gap", out["nontransfer"][0], out["nontransfer"][-1])
