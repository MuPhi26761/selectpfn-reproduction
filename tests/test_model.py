"""Architecture and inference tests for Sections 3 and 4 and Appendix A."""

import numpy as np
import pytest
import torch

from selectpfn.data import Case, dataset
from selectpfn.inference import Distribution, Predictor
from selectpfn.model import Bars, ModelConfig, SelectPFN, native_bf16, remove_columns
from selectpfn.train import config, init_net, sample_numpy, sample_torch, sampling_state


def test_native_bf16_requires_hardware_support(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    chips = {0: (7, 5), 1: (8, 0), 2: (8, 9), 3: (12, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: chips[dev.index])
    assert not native_bf16(torch.device("cpu"))
    assert not native_bf16(torch.device("mps"))
    assert not native_bf16(torch.device("cuda:0"))
    for index in (1, 2, 3):
        assert native_bf16(torch.device("cuda", index))


@pytest.fixture
def model():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    return SelectPFN(ModelConfig(24, 2, 3)).eval()


@pytest.fixture
def batch(model):
    torch.manual_seed(22)
    x = torch.randn(3, 19, 7)
    y = torch.randn(3, 14)
    valid = torch.tensor([[False] * 7, [True] * 7, [False, True, False, True, True, False, False]])
    return x, y, valid


@pytest.mark.parametrize("name,size", [("main-0", 1885314), ("large", 9547266)])
def test_architecture_counts(name, size):
    assert sum(p.numel() for p in init_net(config(name)).parameters()) == size


def test_exclusion_bit_identical(model, batch):
    x, y, mask = batch
    x.requires_grad_()
    pred = model.prediction(x, y, mask)
    changed = x.detach().clone()
    changed.masked_fill_(~mask[:, None, :], float("nan"))
    got = model.prediction(changed, y, mask)
    assert torch.equal(pred, got)
    pred.square().sum().backward()
    assert torch.equal(
        x.grad.masked_select(~mask[:, None, :]), torch.zeros_like(x.grad.masked_select(~mask[:, None, :]))
    )
    assert x.grad[2, :, 1].abs().sum() > 0


def test_padding_and_empty_set(model, batch):
    x, y, mask = batch
    all_prediction = model.prediction(x, y, mask)
    for i in range(len(x)):
        selected = x[i : i + 1, :, mask[i]]
        small = model.prediction(selected, y[i : i + 1])
        torch.testing.assert_close(small[0], all_prediction[i], rtol=2e-5, atol=2e-6)
    empty = model.prediction(x, y, torch.zeros_like(mask))
    assert torch.isfinite(empty).all()
    assert torch.equal(empty, model.prediction(x * 1000, y, torch.zeros_like(mask)))
    padded, allowed = remove_columns(x, mask)
    assert allowed.sum() == mask.sum()
    assert torch.count_nonzero(padded.masked_select(~allowed[:, None, :])) == 0


def test_selection_padding_and_permutations(model, batch):
    x, y, mask = batch
    n = y.shape[1]
    z = x[:, :n]
    q = model.selection(z, y)
    order = torch.randperm(x.shape[-1])
    rows = torch.randperm(n)
    torch.testing.assert_close(q[:, order], model.selection(z[:, :, order], y), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(q, model.selection(z[:, rows], y[:, rows]), atol=1e-6, rtol=1e-5)
    padded = torch.cat([z, torch.randn(len(z), n, 3)], -1)
    valid = torch.ones(len(z), padded.shape[-1], dtype=torch.bool)
    valid[:, 7:] = False
    actual = model.selection(padded, y, valid)
    torch.testing.assert_close(q, actual[:, :7], atol=1e-6, rtol=1e-5)
    assert torch.isneginf(actual[:, 7:]).all()
    with pytest.raises(ValueError):
        model.selection(x, y)


def test_queries_are_separate(model, batch):
    x, y, mask = batch
    z = x.clone()
    z[:, -1] = z[:, -1] * 500
    p = model.prediction(x, y, mask)
    r = model.prediction(z, y, mask)
    assert torch.equal(r[:, :-1], p[:, :-1])
    assert not torch.equal(r[1, -1], p[1, -1])


def test_bar_log_likelihood_and_crps():
    cfg = ModelConfig(bins=12)
    bars = Bars(cfg)
    y = torch.tensor([[-6.0, -3.51, -3.49, -1.0, 0.22, 3.55, 7.0]])
    logits = torch.randn(1, 7, 12)
    prob = logits.softmax(-1)
    z = Distribution(prob.numpy()[0], cfg, 3.0, 1.7)
    target = 3.0 + 1.7 * y.numpy()[0]
    np.testing.assert_allclose(
        z.logpdf(target), -bars.nll(logits, y).numpy()[0] - np.log(1.7), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(z.mean(), 3 + 1.7 * bars.expectation(prob).numpy()[0], atol=1e-6)
    from scipy.integrate import quad
    from scipy.special import erf

    edges = z.edges
    for i, t in enumerate(y.numpy()[0]):

        def cdf(x):
            k = np.searchsorted(edges, x)
            if k == 0:
                return z.p[i, 0] * (1 - erf((-x - cfg.bound) / (cfg.tail * np.sqrt(2))))
            if k == len(edges):
                return 1 - z.p[i, -1] * (1 - erf((x - cfg.bound) / (cfg.tail * np.sqrt(2))))
            return z.p[i, :k].sum() + z.p[i, k] * (x - edges[k - 1]) / z.width

        val = quad(lambda u: (cdf(u) - float(u >= t)) ** 2, -16, 16, points=[*edges, t], epsabs=1e-9)[0]
        np.testing.assert_allclose(1.7 * val, z.crps(target)[i], atol=3e-6)


def test_fixed_subset_prediction_cache(model, tmp_path):
    from dataclasses import asdict

    f = tmp_path / "test.pt"
    torch.save(dict(model_config=asdict(model.cfg), model=model.state_dict()), f)
    net = Predictor(f, device="cpu")
    d = dataset(Case("C", 50, 12, 0.5, 5, 0), m=6)
    q = np.zeros(12)
    q[:3] = 1
    r = net.infer(d.X, d.y, d.test, 16, np.random.default_rng(42), q=q, oracle=d.active)
    assert len(set(map(tuple, r["subsets"]))) == r["unique"] == 1
    assert r["draws"].shape == (16, 6)
    np.testing.assert_array_equal(r["bma"].p, r["mpm"].p)
    q[:] = 0
    q[0] = 0.5
    r = net.infer(d.X, d.y, d.test, 64, np.random.default_rng(42), q=q)
    assert r["unique"] == 2
    zero = net.predict_subsets(d.X, d.y, d.test, [()])[()]
    np.testing.assert_allclose(zero.p, r["mpm"].p)
    scores, selected, refit = net.screen(d.X, d.y, k=4, block=6, rounds=3)
    assert len(scores) == 12 and len(selected) == len(refit) == 4
    np.testing.assert_allclose(refit, net.probabilities(d.X[:, selected], d.y))


def test_sampling_is_stopped_and_capped():
    cfg = config("main-0")
    labels = np.ones((250, 120), dtype=bool)
    labels[:, 40:] = False
    forced, self_select, _, _ = sampling_state(cfg, 0, labels)
    assert not self_select.any()
    assert np.any(forced != labels)
    state = sampling_state(cfg, 10000, labels)
    assert 45 < state[1].sum() < 105
    score = torch.full((250, 120), 20.0, requires_grad=True)
    mask = sample_torch(tuple(map(torch.as_tensor, state)), score)
    assert not mask.requires_grad and mask.sum(-1).max() <= 64
    assert mask[state[1]].sum(-1).min() == 64
    np.testing.assert_array_equal(mask.numpy(), sample_numpy(state, score.detach().sigmoid().numpy()))


@pytest.mark.parametrize("selection", [True, False])
def test_memory_chunks_preserve_gradients(model, batch, selection):
    x, y, mask = batch
    model.train()

    def gradients():
        model.zero_grad(set_to_none=True)
        a = model.selection(x[:, : y.shape[1]], y) if selection else model.prediction(x, y, mask)
        a.square().mean().backward()
        return a.detach(), {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}

    expected, reference = gradients()
    model.checkpoint_cells = 1
    model.chunk_cells = 35
    actual, chunked = gradients()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert chunked.keys() == reference.keys()
    for k in chunked:
        torch.testing.assert_close(chunked[k], reference[k], rtol=5e-5, atol=3e-6)


def test_packed_draws_preserve_each_omission(model, tmp_path):
    from dataclasses import asdict

    from selectpfn.inference import subset_groups

    f = tmp_path / "predict.pt"
    torch.save(dict(model_config=asdict(model.cfg), model=model.state_dict()), f)
    net = Predictor(f, device="cpu")
    d = dataset(Case("C", 50, 12, 0.5, 5, 0), m=6)
    keys = [(), (0,), (1,), (1, 2), (0, 1), (3, 2, 1), (0, 1, 2, 3), (3, 4, 0, 1), (0, 1, 2, 3, 4)]
    groups = list(subset_groups(keys, 56, 1200, True))
    assert len(groups) < len(list(subset_groups(keys, 56, 1200, False)))
    assert all(len(group) * (len(group[-1]) + 1) * 56 <= 1200 for group in groups)
    direct = net.predict_subsets(d.X, d.y, d.test, keys)
    net.packed = True
    packed = net.predict_subsets(d.X, d.y, d.test, keys)
    for k in keys:
        np.testing.assert_allclose(direct[k].p, packed[k].p, rtol=2e-5, atol=2e-7)
    d.X[:, 5:] = np.nan
    altered = net.predict_subsets(d.X, d.y, d.test, keys)
    for k in keys:
        np.testing.assert_array_equal(altered[k].p, packed[k].p)
