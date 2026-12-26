"""Repeat the mathematical invariance checks on actual saved training states.

These checks have no effect on the selection scores used in the paper comparison.
The separate Appendix B.4 score is reserved for the dedicated knockoff evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from selectpfn.data import seed
from selectpfn.evaluate import sign_row, source_info
from selectpfn.inference import Predictor
from selectpfn.model import remove_columns


def distance(x, y):
    return float((x - y).abs().max())


def inspect(model, index, precision, device):
    g = torch.Generator().manual_seed(seed("check-restriction", index))
    n, m, p = 36 + index % 17, 7, 10 + index * 2
    x = torch.randn((3, n + m, p), generator=g, device="cpu")
    y = torch.randn((3, n), generator=g)
    perm = torch.randperm(p, generator=g).to(device)
    rows = torch.randperm(n, generator=g).to(device)
    cols = torch.rand((3, p), generator=g) < 0.25
    cols[0].zero_()
    cols[1, 0] = True
    cols[2, :3] = True
    alt = 50 * torch.randn(x.shape, generator=g)
    perturbed = torch.where(cols.unsqueeze(1), x, alt)
    padded = torch.cat((x, torch.randn((3, n + m, 4), generator=g)), -1)
    valid = torch.arange(p + 4).expand(3, -1) < p
    edit_queries = x.clone()
    edit_queries[:, n + 1 :] = alt[:, n + 1 :]
    x, y, cols, perturbed, padded, valid, edit_queries = [
        v.to(device) for v in (x, y, cols, perturbed, padded, valid, edit_queries)
    ]

    def context():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")

    with torch.inference_mode(), context():
        q = model.selection(x[:, :n], y).sigmoid()
        qr = model.selection(x[:, rows], y[:, rows]).sigmoid()
        qc = model.selection(x[:, :n, perm], y).sigmoid()
        qp = model.selection(padded[:, :n], y, valid).sigmoid()
        conditional = model.prediction(x, y, cols)
        other = model.prediction(perturbed, y, cols)
        alone = model.prediction(edit_queries, y, cols)
        sub, ok = remove_columns(x, cols)
        sentinel = torch.where(ok[:, None, :], sub, torch.ones_like(sub) * 5.0)
        sentinel_out = model.prediction(sentinel, y, valid=ok)
        extra = model.prediction(padded, y, torch.cat([cols, valid[:, p:]], 1))
        assert torch.isfinite(conditional).all() and torch.isfinite(q).all()
        assert torch.equal(conditional, other)
        assert torch.equal(conditional, extra)
        assert not qp[:, p:].count_nonzero()

    xx = x.detach().requires_grad_(True)
    with context():
        # Nonconstant functional of the predictive logits at the first query.
        target = model.prediction(xx, y, cols)[:, 0, ::29].sum()
    derivative = torch.autograd.grad(target, xx)[0]
    excluded = derivative[~cols[:, None, :].expand_as(derivative)]
    outside = derivative[:, n + 1 :]
    assert excluded.count_nonzero() == 0 and outside.count_nonzero() == 0
    assert derivative[1:, n].abs().max() > 0
    return dict(
        p=p,
        n=n,
        subsets=3,
        columns_kept=cols.sum(-1).cpu().tolist(),
        excluded_cells=excluded.numel(),
        excluded_gradient_max=float(excluded.abs().max()),
        excluded_bits_equal=bool(torch.equal(conditional, other)),
        appended_masked_bits_equal=bool(torch.equal(conditional, extra)),
        padding_value_logit_difference=distance(conditional, sentinel_out),
        other_query_logit_difference=distance(conditional[:, 0], alone[:, 0]),
        other_query_gradient_max=float(outside.abs().max()),
        selected_query_gradient_max=float(derivative[1:, n].abs().max()),
        selection_padding_max=distance(q, qp[:, :p]),
        selection_row_permutation_max=distance(q, qr),
        selection_column_permutation_max=distance(q[:, perm], qc),
    )


def run(path, precisions, device, cases, swaps):
    out = {}
    for precision in precisions:
        estimator = Predictor(path, device, precision)
        name, info = source_info(estimator)
        checks = [inspect(estimator.net, i, precision, estimator.device) for i in range(cases)]
        summary = {
            k: max(row[k] for row in checks) for k in checks[0] if k.endswith(("_difference", "_max"))
        }
        summary["excluded_cells"] = sum(r["excluded_cells"] for r in checks)
        summary["subsets"] = sum(r["subsets"] for r in checks)
        summary["exact_restriction"] = all(
            row["excluded_bits_equal"] and row["appended_masked_bits_equal"] for row in checks
        )
        if swaps:
            rows = [sign_row(estimator, i) for i in range(20)]
            summary.update(
                compensated_swap_max=max(r["flip_max"] for r in rows),
                uncompensated_swap_max=max(r["naive_max"] for r in rows),
                repeat_and_compensated_bits=sum(r["bit_equal"] for r in rows),
            )
        else:
            rows = []
        out[precision] = dict(name=name, metadata=info, summary=summary, details=checks, swaps=rows)
        print(precision, name, info["step"], summary, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    p.add_argument("--precisions", default="fp32,bf16")
    p.add_argument("--cases", type=int, default=5)
    p.add_argument("--swaps", action="store_true")
    args = p.parse_args()
    precisions = args.precisions.split(",")
    if args.cases < 1 or not set(precisions) <= {"fp32", "bf16"}:
        p.error("Invalid tests")
    evidence = run(args.checkpoint, precisions, args.device, args.cases, args.swaps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
