"""Two-pass table transformer. Inputs use B x rows x features, with known y first."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    width: int = 128
    layers: int = 6
    heads: int = 4
    bins: int = 256
    bound: float = 3.5
    tail: float = 0.50


class AxialAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        if d % h:
            raise ValueError("width must divide evenly into heads")
        self.h = h
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, context=None, mask=None, chunk_cells=0):
        b, groups, s, d = x.shape
        # All attention along an axis is independent across the parallel axes.
        # Checkpoint these slices separately to bound peak backward memory on a T4.
        if chunk_cells and b * groups * s > chunk_cells:
            limit = max(1, chunk_cells // s)
            flat = x.reshape(b * groups, 1, s, d)
            valid = (
                mask[:, None, :].expand(-1, groups, -1).reshape(b * groups, s) if mask is not None else None
            )
            blocks = []
            for i in range(0, b * groups, limit):
                sl = slice(i, i + limit)
                args = flat[sl], context, valid[sl] if valid is not None else None
                if self.training:
                    z = checkpoint(self.forward, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    z = self.forward(*args)
                blocks.append(z)
            return torch.cat(blocks).reshape(b, groups, s, d)
        # Fuse B x parallel axes for the Flash/memory-efficient CUDA kernels.
        v = self.qkv(self.norm(x)).reshape(b * groups, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = v.unbind(0)
        if context is not None:
            k = k[:, :, :context]
            v = v[:, :, :context]
        if mask is not None:
            mask = mask[:, None, :].expand(-1, groups, -1).reshape(b * groups, 1, 1, s)
        # Bound intermediate score matrices on non-Flash backends and CUDA grid size.
        limit = 60000
        if x.device.type == "mps":
            limit = max(1, min(limit, 12_000_000 // (self.h * s * k.size(-2))))
        if b * groups > limit:
            parts = []
            for i in range(0, b * groups, limit):
                sl = slice(i, i + limit)
                parts.append(
                    F.scaled_dot_product_attention(q[sl], k[sl], v[sl], None if mask is None else mask[sl])
                )
            o = torch.cat(parts, dim=0)
        else:
            o = F.scaled_dot_product_attention(q, k, v, mask)
        return x + self.out(o.transpose(1, 2).reshape(b, groups, s, d))


class Layer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.features = AxialAttention(d, h)
        self.rows = AxialAttention(d, h)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, n, mask, chunk_cells=0):
        x = self.features(x, mask=mask, chunk_cells=chunk_cells)
        x = self.rows(x.transpose(1, 2), context=n, chunk_cells=chunk_cells).transpose(1, 2)
        if chunk_cells and x.numel() // x.shape[-1] > chunk_cells:
            parts = x.reshape(-1, x.shape[-1]).split(chunk_cells)
            if self.training:
                outputs = [
                    checkpoint(self.mlp, part, use_reentrant=False, preserve_rng_state=False)
                    for part in parts
                ]
            else:
                outputs = [self.mlp(part) for part in parts]
            return x + torch.cat(outputs).reshape_as(x)
        return x + self.mlp(x)


class Bars(nn.Module):
    """Uniform interior bins and normalized half-normal tails on standardized y."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.bins < 3 or cfg.bound <= 0 or cfg.tail <= 0:
            raise ValueError("Invalid bar distribution")
        e = torch.linspace(-cfg.bound, cfg.bound, cfg.bins - 1)
        self.register_buffer("edges", e)
        b = cfg.bound + cfg.tail * math.sqrt(2 / math.pi)
        self.register_buffer(
            "centres", torch.cat((e.new_tensor([-b]), (e[1:] + e[:-1]) / 2, e.new_tensor([b])))
        )
        self.width = cfg.bound * 2 / (cfg.bins - 2)
        self.tail = cfg.tail
        self.bound = cfg.bound

    def index(self, y):
        return torch.bucketize(y.contiguous(), self.edges)

    def nll(self, logits, target):
        idx = self.index(target)
        ce = F.cross_entropy(logits.float().flatten(0, -2), idx.reshape(-1), reduction="none").reshape_as(
            target
        )
        ext = (
            math.log(self.tail * math.sqrt(math.pi / 2))
            + 0.5 * ((target.abs() - self.bound) / self.tail).square()
        )
        return ce + torch.where((idx == 0) | (idx == len(self.edges)), ext, math.log(self.width))

    def expectation(self, probs):
        return probs.float() @ self.centres.float()

    def draw(self, probs, generator=None):
        size = probs.shape[:-1]
        idx = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1, generator=generator).reshape(size)
        inner = (
            self.centres[idx]
            + (torch.rand(size, device=idx.device, generator=generator) - 0.5) * self.width
        )
        outer = self.bound + torch.randn(size, device=idx.device, generator=generator).abs() * self.tail
        return torch.where(idx == 0, -outer, torch.where(idx == len(self.edges), outer, inner))


def scalar_encoder(d):
    return nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))


def remove_columns(x, subsets, max_selected=None):
    """Gather exactly the chosen inputs. The padding sentinel is independent of every input."""
    if subsets.dtype != torch.bool or subsets.shape != (x.size(0), x.size(2)):
        raise ValueError("Expected B x p boolean subsets")
    if max_selected is None:
        max_selected = int(subsets.sum(-1).max().item())
    ind = torch.arange(x.size(-1), device=x.device).expand_as(subsets)
    ind = torch.where(subsets, ind, x.size(-1)).sort(dim=-1).values[:, :max_selected]
    valid = ind < x.size(-1)
    x = F.pad(x, (0, 1)).gather(2, ind[:, None, :].expand(-1, x.size(1), -1))
    return x, valid


class SelectPFN(nn.Module):
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.encoder = scalar_encoder(d)
        self.response = scalar_encoder(d)
        self.missing = nn.Parameter(torch.randn(d) * 0.02)
        self.pass_token = nn.Parameter(torch.randn(2, d) * 0.02)
        self.blocks = nn.ModuleList(Layer(d, cfg.heads) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)
        self.size = nn.Linear(2, d)
        self.select = nn.Sequential(
            nn.Linear(5 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)
        )
        self.predict = nn.Linear(d, cfg.bins)
        self.bars = Bars(cfg)
        self.checkpoint_cells = 0
        self.offload_cells = 280000
        self.chunk_cells = 0

    def encode(self, x, y, prediction, valid=None):
        b, r, p = x.shape
        n = y.size(1)
        if n > r or not n or y.shape != (b, n) or (not prediction and n != r):
            raise ValueError(
                "Selection uses context rows only, prediction uses context followed by query rows"
            )
        cells = b * r * (p + 1)
        offload = (
            self.training and x.device.type == "cuda" and self.offload_cells and cells >= self.offload_cells
        )
        chunk = self.chunk_cells or (24000 if offload else 0)
        if chunk and self.training and cells >= chunk:
            hx = checkpoint(self.encoder, x.unsqueeze(-1), use_reentrant=False, preserve_rng_state=False)
        else:
            hx = self.encoder(x.unsqueeze(-1))
        hy = self.response(y.unsqueeze(-1))
        if r > n:
            hy = torch.cat((hy, self.missing.to(hx.dtype).expand(b, r - n, -1)), 1)
        hx = hx + hy.unsqueeze(2)
        h = torch.cat((hx, hy.unsqueeze(2)), 2) + self.pass_token[int(prediction)].to(hx.dtype)
        del hx
        if valid is not None:
            valid = F.pad(valid, (0, 1), value=True)
        for block in self.blocks:
            if self.training and ((self.checkpoint_cells and cells >= self.checkpoint_cells) or offload):
                # Only the input to each recomputed block is offloaded.
                ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
                with ctx:
                    h = checkpoint(block, h, n, valid, chunk, use_reentrant=False, preserve_rng_state=False)
            else:
                h = block(h, n, valid, chunk)
        return self.norm(h)

    def selection(self, x, y, valid=None):
        b, n, p = x.shape
        h = self.encode(x, y, False, valid)
        pooled = torch.cat([h.mean(1), (self.pool(h).softmax(1) * h).sum(1)], dim=-1)
        sz = x.new_tensor([math.log(n), math.log(max(1, p))]).expand(b, 2)
        if valid is not None:
            sz = torch.stack([sz[:, 0], valid.sum(1).clamp(min=1).float().log()], 1)
        shared = torch.cat([pooled[:, -1], self.size(sz)], -1)
        z = (
            self.select(torch.cat([pooled[:, :-1], shared[:, None, :].expand(-1, p, -1)], dim=-1))
            .squeeze(-1)
            .float()
        )
        if valid is not None:
            z = z.masked_fill(~valid, -torch.inf)
        return z

    def prediction(self, x, y, subsets=None, valid=None):
        if subsets is not None:
            if valid is not None:
                raise ValueError("Pass subsets or a pre-gathered table with a padding mask")
            x, valid = remove_columns(x, subsets)
        return self.predict(self.encode(x, y, True, valid)[:, y.size(1) :, -1]).float()

    def forward(self, x, y, subsets=None):
        return self.selection(x, y) if subsets is None else self.prediction(x, y, subsets=subsets)


def device_for(request="auto"):
    if request != "auto":
        return torch.device(request)
    return torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )


def native_bf16(device):
    """Check the selected GPU. Recent PyTorch builds can also emulate BF16."""
    if device.type != "cuda":
        return False
    if torch.version.hip:
        return torch.cuda.is_bf16_supported()
    return torch.cuda.get_device_capability(device)[0] >= 8


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = SelectPFN(ModelConfig(**state["model_config"]))
    net.load_state_dict(state["model"])
    return net.to(device).eval(), {
        k: v for k, v in state.items() if k not in ("model", "optimizer", "scaler")
    }
