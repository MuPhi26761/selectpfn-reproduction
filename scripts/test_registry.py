"""Exercise every named workflow on small models without writing to research results."""

import json
from pathlib import Path

import torch

from selectpfn import bench, evaluate
from selectpfn.model import load_model
from selectpfn.numerics import run as numerics
from selectpfn.plan import PROFILES
from selectpfn.report import build
from selectpfn.train import REGISTRY, config, train


def main():
    root = Path("pilot/registry")
    output = Path("output/verification")
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    torch.set_num_threads(1)
    for name in REGISTRY:
        cfg = config(name, **PROFILES["check"])
        folder = root / "checkpoints" / name
        for steps in (6, 12):
            train(cfg, folder, device="cpu", micro_cells=850, save_every=3, log_every=3, stop_after=steps)
        file = folder / "model-12.pt"
        model, state = load_model(file)
        assert state["step"] == 12 and state["config"] == cfg and len(state["history"]) >= 2
        assert all(torch.isfinite(t).all() for t in model.parameters())
        records[name] = dict(
            step=state["step"],
            tasks=state["tasks"],
            cells=state["cells"],
            sha256=evaluate.state_hash(model),
            studies=evaluate.recommended(name),
            train_segments=len(state["history"]),
        )
        for st in evaluate.recommended(name):
            # Two datasets for each route. Use all 20 sign-flip identities.
            evaluate.run(
                study=st,
                root=root / "results",
                checkpoint=file,
                device="cpu",
                draws=4,
                limit=20 if st == "sign" else 2,
                precision="bf16" if st == "sign" else "fp32",
            )
    for st in ("gp", "meta", "audit", "toy"):
        numerics(st, root=root / "results", limit=2)
    bench.run("support", "ols", limit=2, root=root / "results")
    build(root=root / "results", out=root / "report", draws=20)
    summary = json.loads((root / "report/summary.json").read_text())
    assert len(records) == 17 and not summary["statuses"].get("match")
    flips = list(bench.parts(root / "results/sign/knockoff.jsonl"))
    assert len(flips) == 20 and all(r["bit_equal"] and r["flip_max"] == 0 for r in flips)
    output.joinpath("registry.json").write_text(
        json.dumps(
            dict(profile="check", runs=records, sign_flip=flips, summary=summary["statuses"]), indent=2
        )
        + "\n"
    )
    print("All 17 check workflows passed, including every evaluation route and all 20 swaps.")


if __name__ == "__main__":
    main()
