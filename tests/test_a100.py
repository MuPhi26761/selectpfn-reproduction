"""Small deterministic CPU checks for the A100 decision rules. No CUDA timing claims."""

import copy
import json

import pytest
import torch

from scripts import a100_benchmark as bench
from selectpfn import train


def test_pairing_and_guard():
    ref = [
        dict(round=k, step=i, case_sha256=str(i), lr=0.1, cells=10, b=3, seconds=1.0)
        for k in [0, 1]
        for i in (48068, 53335)
    ]
    x = [dict(v, seconds=0.9) for v in ref]
    timing = bench.scored(ref, x)
    assert min(timing["per_round"]) > 1 and timing["phase3"] == timing["phase2"]
    x[0]["case_sha256"] = "other"
    with pytest.raises(ValueError):
        bench.scored(ref, x)
    candidate = dict(timing=timing, peak_gb=20, fidelity=dict(accepted=True))
    example = dict(variants=dict(auto={}, wide=candidate), gpu=dict(memory_gb=40.0))
    assert bench.select(example) == "wide"
    candidate["fidelity"]["accepted"] = False
    assert bench.select(example) == "auto"
    candidate["fidelity"]["accepted"] = True
    candidate["peak_gb"] = 38
    assert bench.select(example) == "auto"
    with pytest.raises(ValueError):
        bench.as_variant("flash+efficient_short")


def test_cpu_bench_disposable(tmp_path):
    torch.set_num_threads(1)
    cfg = train.config("main-0", cells=500, steps=8, max_rows=60, width=16, layers=1, heads=2, max_p=8)
    folder = tmp_path / "saved"
    train.train(cfg, folder, stop_after=1, device="cpu")
    sha = bench.file_sha(folder / "latest.pt")
    sample = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    before = copy.deepcopy(sample)
    path = tmp_path / "paired.json"
    report = bench.run_trials(
        sample,
        torch.device("cpu"),
        (7000, 19000),
        {"memory_gb": 40},
        path,
        seconds=60,
        workers=0,
        verify_cpu=True,
    )
    assert json.loads(path.read_text())["benchmark_complete"]
    assert bench.file_sha(folder / "latest.pt") == sha
    for k, v in sample["model"].items():
        assert torch.equal(v, before["model"][k])
    for k, state in sample["optimizer"]["state"].items():
        for v, t in state.items():
            assert torch.equal(t, before["optimizer"]["state"][k][v])
    for name in ("auto", "wide"):
        assert report["variants"][name]["fidelity"]["accepted"]
        assert len(report["variants"][name]["records"]) == 6
        assert report["variants"][name]["fidelity"]["maxima"]["rel_grad"] == 0.0
    assert bench.ORIGINAL_SDPA is torch.nn.functional.scaled_dot_product_attention


def test_slice_values_and_backward():
    cfg = train.config("main-0", cells=4000, max_p=9, max_rows=60, width=16, layers=1, heads=2)
    x = torch.randn(3, 18, 8)
    y = torch.randn(3, 13)
    mask = torch.rand(3, 8) < 0.6

    def check(name):
        model = bench.configure(train.init_net(cfg), name)
        sel = model.selection(x[:, :13], y)
        pred = model.prediction(x, y, mask)
        (sel.sum() + pred.sum()).backward()
        return [sel, pred] + [p.grad for p in model.parameters()]

    for x0, x1 in zip(check("auto"), check("no_slice"), strict=True):
        assert torch.equal(x0, x1)


def test_flow_guard():
    from scripts.a100_run import choose_flow

    tests = [
        dict(variant="auto", workers=w, steady_s=t, **{"pass": True})
        for w, t in [(5, 5.0), (7, 4.85), (7, 4.8), (5, 5.0)]
    ]
    assert choose_flow(tests)["workers"] == 7
    tests[1]["pass"] = False
    assert choose_flow(tests)["workers"] == 5
    tests[1].update(steady_s=5.01, **{"pass": True})
    assert choose_flow(tests)["workers"] == 5


def test_prefetch_order_and_inputs():
    from scripts.a100_run import prefetched_batches

    cfg = train.config("main-0", cells=500, steps=20, max_rows=60, max_p=8)

    def ids(batches):
        return [(i, bench.prepare(i, cfg, data)[-1]) for i, data in batches]

    regular = ids(train.batches(cfg, 1, 19, 0))
    assert ids(prefetched_batches(cfg, 1, 19, 2)) == regular
    assert ids(prefetched_batches(cfg, 1, 19, 0)) == regular


def test_packaged_callbacks_and_cleanup(tmp_path):
    from scripts import a100_run as runner

    cfg = train.config("main-0", cells=500, steps=8, max_rows=60, width=16, layers=1, heads=2, max_p=8)
    original = (train.batches, train.init_net, train.write_checkpoint, train.update_batch)
    dest = tmp_path / "isolated"
    with runner.training_mode("no_slice", dest, {"memory_gb": 40}, 0, True, prefetch=8):
        train.train(cfg, dest, device="cpu", workers=0, stop_after=2)
        result = torch.load(dest / "latest.pt", map_location="cpu", weights_only=True)
        assert result["step"] == 2
        assert result["history"][-1]["loader_prefetch"] == 8
        assert result["history"][-1]["benchmark_option"] == "no_slice"
    assert original == (train.batches, train.init_net, train.write_checkpoint, train.update_batch)


def test_stable_draws_and_sample_size():
    from scripts.a100_audit import paired_ci

    cfg = train.config("main-0")
    pooled = bench.PHASE2 + bench.PHASE3 + bench.STRESS
    shapes = [bench.batch_spec(i, cfg) for i in pooled]
    assert len(set(pooled)) == 40
    assert sum(b for r, n, p, b in shapes) == 3682
    assert sum(r * b * p for r, n, p, b in shapes) == 14032839
    assert sum(b > 1 and r * b * p > bench.SPLIT for r, n, p, b in shapes[:36]) == 1
    assert max(p for r, n, p, b in shapes) == 487
    base = [dict(step=i, seconds=1 + j) for i in pooled for j in (0, 1)]
    test = [dict(step=r["step"], seconds=r["seconds"] * 0.5) for r in base]
    assert paired_ci(base, test, 100) == [2.0, 2.0]


def test_guard_rejects_faster_inaccurate_result():
    thresholds = {k: 0.0 for k in bench.THRESHOLDS}
    assert bench.summary([thresholds])["accepted"]
    for k, v in bench.THRESHOLDS.items():
        sample = dict(thresholds)
        sample[k] = v + 1
        assert not bench.summary([sample])["accepted"]
