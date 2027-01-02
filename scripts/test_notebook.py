"""Execute the unmodified notebook in an isolated kernel, then verify restart semantics."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    scratch = Path("tmp/notebook-tests").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=scratch))
    # The kernel must have no access via PYTHONPATH to the project code.
    os.environ.pop("PYTHONPATH", None)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(root / "jupyter")
    os.environ["IPYTHONDIR"] = str(root / "ipython")
    os.environ["MPLCONFIGDIR"] = str(root / "mpl")
    os.environ["XDG_CACHE_HOME"] = str(root / "cache")
    os.environ["JUPYTER_PLATFORM_DIRS"] = "1"
    output = Path("output/verification")
    output.mkdir(exist_ok=True, parents=True)
    stats = []
    for rep in range(2):
        book = nbformat.read("docs/notebooks/SelectPFN_Colab.ipynb", as_version=4)
        nbformat.validate(book)
        client = NotebookClient(
            book, timeout=400, kernel_name="python3", resources={"metadata": {"path": str(root)}}
        )
        client.execute()
        base = root / "SelectPFN-runs/check"
        ckpt = base / "checkpoints/main-0"
        assert (ckpt / "model-12.pt").exists()
        record = json.loads((ckpt / "training.jsonl").read_text().splitlines()[-1])
        assert record["step"] == 12
        summary = json.loads((base / "report/summary.json").read_text())
        assert summary["entries"] == 1465
        assert not summary["statuses"].get("match")
        generated = sorted((base / "results").rglob("*.jsonl"))
        raw = {str(p.relative_to(base)): digest(p) for p in generated}
        counts = {str(p.relative_to(base)): len(p.read_text().splitlines()) for p in generated}
        assert sum(counts.values()) == 9, counts
        metrics = dict(record=record, checkpoint=digest(ckpt / "latest.pt"), rows=counts, files=raw)
        stats.append(metrics)
        print("Pass", rep + 1, record["step"], counts, flush=True)
        if rep == 0:
            # Remove temporary paths from the transcript only.
            for c in book.cells:
                for out in c.get("outputs", []):
                    if out.get("output_type") == "stream":
                        out.text = out.text.replace(str(root), "./local-check").replace(
                            sys.executable, "python"
                        )
                c.metadata.pop("execution", None)
            nbformat.write(book, output / "SelectPFN_Colab.executed.ipynb")
    assert stats[0] == stats[1], "Rerun changed saved results"
    (output / "notebook.json").write_text(
        json.dumps(
            dict(
                profile="check",
                passes=2,
                unchanged=True,
                notebook_sha256=digest(Path("docs/notebooks/SelectPFN_Colab.ipynb")),
                **stats[0],
            ),
            indent=2,
        )
        + "\n"
    )
    print("Rerun preserved model, optimizer and all raw record digests.")


if __name__ == "__main__":
    main()
