"""Public model files pinned to a revision and digest."""

import os
from functools import lru_cache
from pathlib import Path

from .data import REAL, fetch_file, real_matrix

MODELS = {
    "linear": (
        "schiekiera/LinearPFN",
        "e74cf1232063f820a20d8f51ed7577fafa984bd5",
        "linearpfn_strong.pt",
        "4ed4e0bd81035c27cdd0902db9f6068612342a3de4a0692c3a5cdb7167bff5a9",
    ),
    "tab": (
        "Prior-Labs/TabPFN-v2-reg",
        "02a44705ff7790b50cded404bc59adb94da456a1",
        "tabpfn-v2-regressor.ckpt",
        "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736",
    ),
}


@lru_cache(maxsize=2)
def checkpoint(name):
    repo, commit, file, digest = MODELS[name]
    return fetch_file(
        f"https://huggingface.co/{repo}/resolve/{commit}/{file}",
        Path(os.environ.get("PFN_ASSETS", "checkpoints")) / file,
        digest,
    )


if __name__ == "__main__":
    for key in REAL:
        print(key, real_matrix(key)[0].shape)
    for key in MODELS:
        print(key, checkpoint(key))
