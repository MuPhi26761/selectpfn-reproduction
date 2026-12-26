"""Rebuild v1 from its published source. Only reuse the arXiv imprint from the input PDF."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pymupdf as fitz
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, NameObject


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    base = Path("tmp/pdfs")
    source = Path("reference/arxiv-2610.21950v1.tar.gz")
    source.parent.mkdir(parents=True, exist_ok=True)
    directory = base / "tex"
    directory.mkdir(exist_ok=True, parents=True)
    if not source.exists():
        urllib.request.urlretrieve("https://arxiv.org/src/2610.21950v1", source)
    assert sha(source) == "ebb9d11b7ecd020b69ff79875eb6c152937d74d0e9ae0274f08c3a4287d41d0e"
    assert sha(args.input) == "998fc7f1408eee77315c077f539f7155a4ba1d3f73ffe21bb03f44af6b0a131a"
    with tarfile.open(source) as tar:
        tar.extractall(directory, filter="data")
    # Keep page 56's list spacing consistent with the hosted TeX Live build.
    manuscript = directory / "main.tex"
    anchor = r"\paragraph{Implementation choices that affect the comparisons.}"
    source_text = manuscript.read_text()
    assert source_text.count(anchor) == 1
    (directory / "original.tex").write_text(source_text)
    manuscript.write_text(source_text.replace(anchor, r"\enlargethispage{-2.7375pt}" + "\n" + anchor))
    env = dict(os.environ, SOURCE_DATE_EPOCH="1792113586", FORCE_SOURCE_DATE="1", TZ="UTC")
    for i in range(3):
        with (base / f"latex-{i + 1}.log").open("wb") as log:
            sp.run(
                ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex"],
                cwd=directory,
                env=env,
                stdout=log,
                check=True,
            )
    original = PdfReader(args.input)
    imprint = original.pages[0]["/Resources"]["/XObject"]["/ArXivWatermark"]
    pagecode = original.pages[0]["/Contents"][-1].get_object().get_data()
    assert pagecode == b"q 0 1 -1 0 45.9200 215.5200 cm /ArXivWatermark Do Q"
    out = PdfWriter(clone_from=directory / "main.pdf")
    page = out.pages[0]
    from pypdf.generic import DictionaryObject

    xob = page["/Resources"].setdefault(NameObject("/XObject"), DictionaryObject())
    xob[NameObject("/ArXivWatermark")] = imprint.clone(out).indirect_reference

    def stream(code):
        obj = DecodedStreamObject()
        obj.set_data(code)
        return out._add_object(obj)

    page[NameObject("/Contents")] = ArrayObject(
        [stream(b"q\n"), page.raw_get("/Contents"), stream(b"\nQ\n" + pagecode)]
    )
    final = Path("output/pdf/SelectPFN-rebuilt.pdf")
    final.parent.mkdir(exist_ok=True, parents=True)
    out.write(final)
    doc1, doc2 = fitz.open(args.input), fitz.open(final)
    assert len(doc1) == len(doc2) == 59
    rows = []
    for p, q in zip(doc1, doc2):
        a, b = [t.get_pixmap(dpi=144, alpha=False) for t in (p, q)]
        aa, bb = [np.frombuffer(t.samples, dtype=np.uint8).reshape(-1, 3) for t in (a, b)]
        rows.append(
            dict(
                page=p.number + 1,
                changed_pixels=int((aa != bb).any(axis=1).sum()),
                pixels=len(aa),
                text_equal=p.get_text() == q.get_text(),
                sha256=hashlib.sha256(b.samples).hexdigest(),
            )
        )
    report = dict(
        original_sha256=sha(args.input),
        source_sha256=sha(source),
        rebuilt_sha256=sha(final),
        engine="PyMuPDF " + fitz.VersionBind,
        dpi=144,
        pages=rows,
    )
    Path("reference/render_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Changed pixels",
        sum(row["changed_pixels"] for row in rows),
        "Text differences",
        [r["page"] for r in rows if not r["text_equal"]],
    )
    assert all(r["changed_pixels"] == 0 and r["text_equal"] for r in rows)


if __name__ == "__main__":
    main()
