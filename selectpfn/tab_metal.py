"""Apple Silicon evaluation of the pinned TabPFN v2 regression encoder.

Only the transformer stack is replaced in a short context manager. Preprocessing,
feature embeddings, response encoding, distribution decoding and the complete
ensemble are handled by the public tabpfn package. The default CLI and Colab
never use this path. This adapter is specific to the audited 2.0.9 regression
weights and is intended for single-process inference, without concurrency.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

_WEIGHTS = {}


def weights(stack, dtype):
    import mlx.core as mx

    if dtype in _WEIGHTS:
        return _WEIGHTS[dtype]

    def make(v):
        return mx.array(v.detach().cpu().contiguous().numpy()).astype(dtype)

    params = []
    if len(stack.layers) != 12:
        raise ValueError("This path requires the pinned 12-layer regressor")
    for block in stack.layers:
        if (
            block.pre_norm
            or block.second_mlp
            or block.two_sets_of_queries
            or not block.multiquery_item_attention_for_test_set
        ):
            raise ValueError("Unsupported TabPFN architecture")
        arrays = []
        for a in (block.self_attn_between_features, block.self_attn_between_items):
            w = a._w_qkv
            if tuple(w.shape) != (3, 6, 32, 192) or a.softmax_scale is not None or a.dropout_p:
                raise ValueError("Unexpected attention layout")
            arrays.extend((make(w.reshape(-1, 192).T), make(a._w_out.reshape(192, 192))))
        if any(
            ln.weight is not None or ln.bias is not None or ln.eps != 1.0e-5 for ln in block.layer_norms
        ):
            raise ValueError("Unexpected affine layer normalization")
        if block.mlp.activation.name not in ("GELU", "RELU"):
            raise ValueError("Unrecognized activation")
        arrays.extend((make(block.mlp.linear1.weight.T), make(block.mlp.linear2.weight.T)))
        mx.eval(arrays)
        params.append((*arrays, block.mlp.activation.name))
    _WEIGHTS[dtype] = params
    return params


def attention(q, k, v):
    import mlx.core as mx

    def heads(a):
        return a.reshape(a.shape[0], a.shape[1], -1, 32).transpose(0, 2, 1, 3)

    q, k, v = map(heads, (q, k, v))
    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(32.0))
    return y.transpose(0, 2, 1, 3).reshape(y.shape[0], y.shape[2], 192)


def block(h, params, n, cached, save):
    import mlx.core as mx
    import mlx.nn as nn

    def norm(a):
        return mx.fast.layer_norm(a, None, None, 1e-5)

    fq, fo, rq, ro, a, b, activation = params
    q, k, v = mx.split(h @ fq, 3, axis=-1)
    h = norm(h + attention(q, k, v) @ fo).swapaxes(0, 1)
    if n:
        q, k, v = mx.split(h[:, :n] @ rq, 3, axis=-1)
        context = attention(q, k, v)
        kv = (mx.contiguous(k[:, :, :32]), mx.contiguous(v[:, :, :32]))
    else:
        kv = cached
    if n < h.shape[1]:
        out = attention(h[:, n:] @ rq[:, :192], *kv)
        z = mx.concatenate((context, out), axis=1) if n else out
    else:
        z = context
    h = norm(h + z @ ro).swapaxes(0, 1)
    middle = nn.gelu(h @ a) if activation == "GELU" else nn.relu(h @ a)
    return norm(h + middle @ b), kv if save else None


def execute(self, x, *, half_layers=False, single_eval_pos=None, cache_trainset_representation=False, **kw):
    import mlx.core as mx

    precision = os.getenv("TAB_METAL_PRECISION", "fp32")
    dtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[precision]
    if kw or x.shape[0] != 1 or half_layers or x.requires_grad or x.shape[-1] != 192:
        raise ValueError("Use the standard PyTorch path for other TabPFN protocols")
    n = single_eval_pos or 0
    params = weights(self, dtype)
    save = cache_trainset_representation and n > 0
    if save:
        self._apple_kv = []
    if not n and not hasattr(self, "_apple_kv"):
        raise ValueError("Missing context")
    h = mx.array(x[0].detach().cpu().contiguous().numpy()).astype(dtype)
    for i, layer in enumerate(params):
        h, kv = block(h, layer, n, None if n else self._apple_kv[i], save)
        if save:
            self._apple_kv.append(kv)
        if h.shape[0] * h.shape[1] > 80000 and i % 3 == 2:
            mx.eval(h)
    if save:
        mx.eval(h, self._apple_kv)
    # This audited regressor only decodes the final (target) token of each row.
    # Returning the other cells is optional when checking layer-level parity.
    if not os.getenv("TAB_METAL_ALL_TOKENS"):
        h = h[:, -1:, :]
    return torch.from_numpy(np.array(h.astype(mx.float32)))[None]


@contextmanager
def accelerated():
    from importlib.metadata import version

    os.environ.setdefault("MLX_ENABLE_TF32", "0")
    if os.environ["MLX_ENABLE_TF32"] != "0":
        raise RuntimeError("Run TabPFN Metal with MLX_ENABLE_TF32=0 for float32 fidelity")
    import mlx.core as mx
    from tabpfn.model.transformer import LayerStack

    if version("tabpfn") != "2.0.9":
        raise RuntimeError("Only 2.0.9 is supported on this path")
    mx.set_cache_limit(384 * 1024**2)
    with patch.object(LayerStack, "forward", execute):
        yield
