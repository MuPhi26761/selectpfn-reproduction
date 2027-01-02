"""Build a single-purpose, opt-in version of the audited Studies notebook."""

from pathlib import Path
import nbformat as nb

from scripts.test_studies import configured

TARGET = Path("docs/notebooks/archive/SelectPFN_GP.ipynb")


def build():
    book = configured(
        profile="paper",
        stage="pipeline",
        models="gp",
        studies="auto",
        session_minutes=45,
        workers=2,
        cpu_controls="",
        eval_precision="auto",
        max_prediction_cells=144000,
        automatic_gpu_memory=True,
        training_microbatch_cells=147000,
        fast_draws=True,
        save_to_drive=False,
        dry_run=True,
        resume_sha256="",
        download_snapshot=True,
    )
    book.metadata.colab.name = TARGET.name
    book.cells[0].source = """# SelectPFN · Exact-posterior experiment
**Small-network runs for Table 7 in [Bin Luo, arXiv 2610.21950v1](https://arxiv.org/abs/2610.21950v1)**

Run all cells for a preview. With **dry_run** checked, the notebook shows the plan and does not train. To run a timed segment on a GPU, clear **dry_run** and execute all cells. This notebook uses its own temporary storage by default. Download the ZIP before disconnecting. Never load an untrusted checkpoint.

The small GP network is trained for 25,000 updates, evaluated on 2,000 held-out datasets, then trained for 75,000 additional updates and evaluated again. The reference posterior is a distinct calculation over the full set of subsets. Its records are included separately in the reproduction package."""
    book.cells[2].source = """### Resuming a checkpoint
Within this runtime, repeat the last cell. On another runtime, enter the SHA-256 from an earlier export in **resume_sha256** and provide that archive when asked. The checkpoint contains the saved weights, optimizer state for unfinished training and dataset counters.

**Resource controls** limit work in a single session. Full training uses 350,000 cells per update as the target. The last cell adjusts microbatch size for accelerator memory without altering the simulated batch or the learning-rate schedule. Training and evaluation stop at the session limit after the current unit of work. Allow extra time for saving and transfer."""
    # Every cell from the implementation through the trial driver remains self-contained.
    last = book.cells[6]
    header = """#@title 5 · Run the next timed segment and download the results
if device == "cuda" and automatic_gpu_memory:
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    training_microbatch_cells = 380000 if gib >= 35 else 215000 if gib >= 21 else 147000
    workers = 3 if gib >= 35 else 2
    print("GPU", torch.cuda.get_device_name(0), "microbatch target", training_microbatch_cells)
"""
    last.source = header + last.source.split("\n", 1)[1] + "\n\n" + book.cells[7].source.split("\n", 1)[1]
    book.cells = book.cells[:7]
    for i, c in enumerate(book.cells):
        c.id = f"gp-{i:02d}"
        if c.cell_type == "code":
            compile(c.source, f"gp-{i}", "exec")
    nb.validate(book)
    nb.write(book, TARGET)
    print(TARGET, len(book.cells), "cells")


if __name__ == "__main__":
    build()
