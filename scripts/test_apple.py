"""Cross-engine numerical tests. Only required for the optional Metal backend."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from selectpfn import apple
from selectpfn.model import ModelConfig, SelectPFN
from selectpfn.train_apple import adamw


def compare(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return dict(maximum=float(np.max(abs(a - b))), rms=float(np.mean((a - b) ** 2) ** 0.5))


def differences(g0, g1):
    return max(compare(g0[k], g1[k])["maximum"] for k in g0)


def test_apple():
    r = np.random.default_rng(42)
    torch.manual_seed(457)
    torch.set_num_threads(1)
    cfg = ModelConfig(64, 2, 4)
    net = SelectPFN(cfg)
    w = apple.weights(net)
    x = r.normal(size=(2, 103, 23)).astype("f")
    y = r.normal(size=(2, 80)).astype("f")
    flag = np.arange(23)[None, :] < np.array([17, 22])[:, None]
    obs = r.integers(256, size=(2, 23)).astype(np.int32)
    truth = (r.random((2, 23)) > 0.5).astype("f")
    xx, yy, valid, idx, lab = map(mx.array, (x, y, flag, obs, truth))
    with torch.inference_mode():
        primary = net.selection(torch.from_numpy(x[:, :80]), torch.from_numpy(y)).numpy()
        logits = net.prediction(
            torch.from_numpy(x), torch.from_numpy(y), valid=torch.from_numpy(flag)
        ).numpy()
    original = (apple.CHUNK_CELLS, apple.CHUNK_TRIGGER)
    result = {}
    for dtype in (mx.float32, mx.bfloat16):
        measurements = []
        for limit in (0, 385):
            apple.CHUNK_CELLS = limit
            apple.CHUNK_TRIGGER = limit
            weights = apple.cast(w, dtype)
            q = apple.selection(weights, cfg, xx[:, :80].astype(dtype), yy.astype(dtype))
            z = apple.prediction(weights, cfg, xx.astype(dtype), yy.astype(dtype), valid)
            (bce, _), g = mx.value_and_grad(lambda p: apple.bce(p, cfg, xx[:, :80], yy, lab, dtype, True))(
                w
            )
            loss, h = mx.value_and_grad(lambda p: apple.ce(p, cfg, xx, yy, valid, idx, dtype, True))(w)
            mx.eval(q, z, g, h, bce, loss)
            measurements.append((q, z, g, h, float(bce), float(loss)))
        a, b = measurements
        diffs = dict(
            selection=compare(a[0], primary),
            prediction=compare(a[1], logits),
            selection_split=compare(a[0], b[0]),
            prediction_split=compare(a[1], b[1]),
            selection_grad_diff=differences(a[2], b[2]),
            prediction_grad_diff=differences(a[3], b[3]),
            loss_diff=max(abs(a[4] - b[4]), abs(a[5] - b[5])),
        )
        result[str(dtype)] = diffs
        print(dtype, diffs, flush=True)
        if dtype == mx.float32:
            assert max(diffs["selection"]["maximum"], diffs["prediction"]["maximum"]) < 5.0e-5
            assert max(diffs["selection_grad_diff"], diffs["prediction_grad_diff"]) < 5.0e-5
            assert diffs["loss_diff"] < 1.0e-5
        else:
            assert max(diffs["selection_split"]["maximum"], diffs["prediction_split"]["maximum"]) < 0.05
            assert max(diffs["selection_grad_diff"], diffs["prediction_grad_diff"]) < 0.01
    apple.CHUNK_CELLS, apple.CHUNK_TRIGGER = original
    # Compare one clipped AdamW update using identical gradients.
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, betas=(0.9, 0.95), weight_decay=0.01)
    grads = {k: r.normal(size=v.shape).astype("f") for k, v in net.named_parameters()}
    for k, v in net.named_parameters():
        v.grad = torch.from_numpy(grads[k])
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    zero = {k: mx.zeros_like(v) for k, v in w.items()}
    new, _, _, _ = adamw(w, {k: mx.array(v) for k, v in grads.items()}, zero, zero, 0.0003, 1)
    result["adamw_max_abs"] = differences(apple.weights(net), new)
    print("AdamW", result["adamw_max_abs"])
    assert result["adamw_max_abs"] < 2.0e-6
    folder = Path("output/verification")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metal.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    test_apple()
