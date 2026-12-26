"""Optional Apple Silicon executor for the same layer equations and parameter keys.

PyTorch is the reference implementation and the only backend used in Colab.
MLX is imported only by Apple-specific commands.
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

CHUNK_CELLS = int(os.environ.get("SELECTPFN_MLX_CHUNK", "24576"))
CHUNK_TRIGGER = int(os.environ.get("SELECTPFN_MLX_TRIGGER", "65536"))


def weights(net):
    return {k: mx.array(v.detach().float().cpu().numpy()) for k, v in net.named_parameters()}


def to_torch(net, params):
    import torch

    mx.eval(params)
    net.load_state_dict(
        {
            **net.state_dict(),
            **{k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in params.items()},
        }
    )
    return net


def linear(w, key, x):
    return mx.addmm(w[key + ".bias"], x, w[key + ".weight"].T)


def norm(w, key, x):
    return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1.0e-5)


def attend(w, key, x, heads, context=None, mask=None, allow_split=True):
    b, groups, s, d = x.shape
    if allow_split and CHUNK_CELLS and b * groups * s > CHUNK_TRIGGER:
        # Split the independent batch dimension. Every query retains its complete
        # set of keys. In backward, materialize one slice at a time.
        limit = max(1, CHUNK_CELLS // s)
        flat = mx.contiguous(x.reshape(b * groups, 1, s, d))
        keep = (
            None
            if mask is None
            else mx.broadcast_to(mask[:, None, :], (b, groups, s)).reshape(b * groups, s)
        )
        local = {k: v for k, v in w.items() if k.startswith(key + ".")}
        blocks = []
        for i in range(0, b * groups, limit):
            part = flat[i : i + limit]
            if keep is None:
                fun = mx.checkpoint(lambda p, t: attend(p, key, t, heads, context, None, False))
                blocks.append(fun(local, part))
            else:
                fun = mx.checkpoint(lambda p, t, valid: attend(p, key, t, heads, context, valid, False))
                blocks.append(fun(local, part, keep[i : i + limit]))
        return mx.concatenate(blocks, axis=0).reshape(b, groups, s, d)
    a = linear(w, key + ".qkv", norm(w, key + ".norm", x))
    q, k, v = mx.split(a, 3, axis=-1)

    def split(t):
        return t.reshape(b * groups, s, heads, d // heads).transpose(0, 2, 1, 3)

    q, k, v = map(split, (q, k, v))
    if context is not None:
        k, v = k[:, :, :context], v[:, :, :context]
    if mask is not None:
        mask = mx.broadcast_to(mask[:, None, :], (b, groups, s)).reshape(b * groups, 1, 1, s)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(d // heads), mask=mask)
    return x + linear(w, key + ".out", z.transpose(0, 2, 1, 3).reshape(b, groups, s, d))


def layer(w, k, h, cfg, n, mask):
    h = attend(w, k + "features", h, cfg.heads, mask=mask)
    h = attend(w, k + "rows", h.swapaxes(1, 2), cfg.heads, context=n).swapaxes(1, 2)
    a = linear(w, k + "mlp.1", norm(w, k + "mlp.0", h))
    return h + linear(w, k + "mlp.3", nn.gelu(a))


def encode(w, cfg, x, y, prediction, valid=None, remat=False):
    b, r, p = x.shape
    n = y.shape[1]

    def scalar(key, x):
        return linear(w, key + ".2", nn.gelu(linear(w, key + ".0", x[..., None])))

    hx = scalar("encoder", x)
    hy = scalar("response", y)
    if r > n:
        hy = mx.concatenate([hy, mx.broadcast_to(w["missing"], (b, r - n, cfg.width))], axis=1)
    h = (
        mx.concatenate([hx + hy[:, :, None, :], hy[:, :, None, :]], axis=2)
        + w["pass_token"][int(prediction)]
    )
    if valid is not None:
        valid = mx.concatenate([valid, mx.ones((b, 1), mx.bool_)], axis=1)
    for i in range(cfg.layers):
        k = f"blocks.{i}."
        if remat:
            fn = mx.checkpoint(lambda w, h, k=k: layer(w, k, h, cfg, n, valid))
            h = fn(w, h)
        else:
            h = layer(w, k, h, cfg, n, valid)
    return norm(w, "norm", h)


def selection(w, cfg, x, y, valid=None, remat=False):
    b, n, p = x.shape
    h = encode(w, cfg, x, y, False, valid, remat)
    weights = mx.softmax(linear(w, "pool", h), axis=1, precise=True)
    pooled = mx.concatenate([mx.mean(h, axis=1), mx.sum(weights * h, axis=1)], axis=-1)
    if valid is None:
        sz = mx.broadcast_to(mx.array([math.log(n), math.log(p)], h.dtype), (b, 2))
    else:
        sz = mx.stack(
            [mx.full((b,), math.log(n)), mx.log(mx.maximum(mx.sum(valid, axis=1), 1))], axis=1
        ).astype(h.dtype)
    shared = mx.concatenate([pooled[:, -1], linear(w, "size", sz)], axis=-1)
    z = mx.concatenate(
        [pooled[:, :-1], mx.broadcast_to(shared[:, None, :], (b, p, 3 * cfg.width))], axis=-1
    )
    z = nn.gelu(linear(w, "select.0", z))
    z = nn.gelu(linear(w, "select.2", z))
    logit = linear(w, "select.4", z).squeeze(-1).astype(mx.float32)
    return logit if valid is None else mx.where(valid, logit, -mx.inf)


def prediction(w, cfg, x, y, valid=None, remat=False):
    h = encode(w, cfg, x, y, True, valid, remat)
    return linear(w, "predict", h[:, y.shape[1] :, -1]).astype(mx.float32)


def cast(w, dtype):
    return {k: v.astype(dtype) for k, v in w.items()}


def bce(w, cfg, x, y, target, dtype=mx.bfloat16, remat=False):
    logits = selection(cast(w, dtype), cfg, x.astype(dtype), y.astype(dtype), remat=remat)
    loss = mx.mean(mx.logaddexp(mx.zeros_like(logits), logits) - target * logits)
    return loss, mx.stop_gradient(mx.sigmoid(logits))


def ce(w, cfg, x, y, valid, target, dtype=mx.bfloat16, remat=False):
    logits = prediction(cast(w, dtype), cfg, x.astype(dtype), y.astype(dtype), valid, remat)
    return mx.mean(nn.losses.cross_entropy(logits, target))
