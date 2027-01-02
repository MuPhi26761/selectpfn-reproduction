"""Build the independent PDF companion from the measured ledgers and audit files."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pymupdf as fitz
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = A4
M = 43
WIDTH = W - 2 * M
INK = "#113746"
TEXT = "#203F4E"
MUTED = "#4E6572"
PALE = "#F0F5F5"
LINE = "#D7E2E4"
TEAL = "#006B5F"
BLUE = "#235F95"
RUST = "#A54C26"
WHITE = "#FFFFFF"
OUT = Path("output/pdf")
WORK = Path("tmp/pdfs/independent")
PROOF = Path("output/verification")
REF = Path("reference")
SENSE = Path("results/sensitivity")
NAMES = {
    "main-0": "SelectPFN",
    "large": "SelectPFN-L",
    "ablation": "Ablation",
    "tab_perm": "TabPFN permutation",
    "tab_shap": "TabPFN SHAP",
    "dart": "DART",
    "hsic": "HSIC-Lasso",
    "lasso": "Lasso",
    "knockoff": "SelectPFN",
    "rf": "Random forest",
    "linear": "LinearPFN",
    "bart": "BART",
    "mcp": "MCP",
    "scad": "SCAD",
    "enet": "Elastic net",
    "dc": "DC-SIS",
    "group": "Group-MCP",
    "lassonet": "LassoNet",
    "sparse": "Sparse BNN",
    "gpard": "GP-ARD",
    "gp-25k": "GP, first stage",
    "gp-100k": "GP, final stage",
    "gp-large": "GP, large",
    "main-1": "SelectPFN, seed 1",
    "main-2": "SelectPFN, seed 2",
}


def read(p):
    with p.open(newline="") as fp:
        return list(csv.DictReader(fp))


def load(p):
    return json.loads(p.read_text())


def pretty(k):
    return NAMES.get(k, k)


def num(x, prec=3):
    return f"{float(x):.{prec}f}" if x is not None and x != "" else "-"


def count(x):
    return f"{int(x):,}" if x is not None and x != "" else "-"


def fonts():
    src = Path(importlib.util.find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
    for alias, name in [
        ("Body", "DejaVuSans"),
        ("Bold", "DejaVuSans-Bold"),
        ("Book", "DejaVuSerif"),
        ("BookB", "DejaVuSerif-Bold"),
    ]:
        pdfmetrics.registerFont(TTFont(alias, str(src / (name + ".ttf"))))


def sw(s, font, size):
    return pdfmetrics.stringWidth(str(s), font, size)


def svg_image(path):
    dest = WORK / (path.stem + ".png")
    with fitz.open(path) as file:
        page = file[0]
        page.get_pixmap(matrix=fitz.Matrix(2.6, 2.6), alpha=False).save(dest)
        return dest, page.rect.height / page.rect.width


class Report:
    def __init__(self, src, output):
        self.src = src
        self.summary = load(src / "summary.json")
        self.raw = read(src / "comparison.csv")
        self.detail = load(src / "details.json")
        self.lookup = {(int(r["table"]), r["row"], r["metric"], r["statistic"]): r for r in self.raw}
        self.coverage = read(src / "coverage.csv")
        self.states = {(r["study"], r["method"]): r for r in self.coverage}
        self.output = output
        self.c = canvas.Canvas(str(output), pagesize=A4, pageCompression=1, invariant=1)
        self.c.setTitle("SelectPFN | Independent reproduction report")
        self.c.setAuthor("Independent reproduction project")
        self.c.setSubject("Comparison with arXiv 2610.21950v1")
        self.page = 0
        self.y = 0
        self.bottoms = []

    def ink(self, color):
        self.c.setFillColor(HexColor(color))

    def text(self, x, y, s, size=9, font="Body", color=TEXT, align="left", limit=None):
        s = str(s)
        if limit and sw(s, font, size) > limit:
            size *= limit / sw(s, font, size)
            if size < 7.1:
                raise RuntimeError(f"Text too long on page {self.page}: {s}")
        self.ink(color)
        self.c.setFont(font, size)
        if align == "right":
            self.c.drawRightString(x, y, s)
        elif align == "center":
            self.c.drawCentredString(x, y, s)
        else:
            self.c.drawString(x, y, s)

    def rect(self, x, y, w, h, color):
        self.ink(color)
        self.c.rect(x, y, w, h, stroke=0, fill=1)

    def rule(self, y, x=M, w=WIDTH, color=LINE):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(0.6)
        self.c.line(x, y, x + w, y)

    def finish(self):
        if not self.page:
            return
        if self.y < 44:
            raise RuntimeError(f"Page {self.page} ends at {self.y:.1f}")
        self.bottoms.append(round(self.y, 1))
        self.rule(41)
        self.text(
            M, 25, "SelectPFN     /     Independent reproduction of arXiv 2610.21950v1", 7.7, "Body", MUTED
        )
        self.text(W - M, 25, f"{self.page:02d}", 8.2, "Bold", TEAL, "right")
        self.c.showPage()

    def start(self, kicker, title, subtitle):
        self.finish()
        self.page += 1
        self.c.bookmarkPage(f"page{self.page}")
        self.c.addOutlineEntry(title, f"page{self.page}")
        self.rect(M, H - 42, 18, 3, TEAL)
        self.text(M + 27, H - 44, kicker.upper(), 8, "Bold", TEAL)
        self.text(W - M, H - 44, "EXPERIMENTAL RECORD", 7.6, "Bold", MUTED, "right")
        self.text(M, H - 84, title, 23.5, "BookB", INK, limit=WIDTH)
        self.y = H - 104
        self.para(subtitle, size=10.4, gap=13, color=TEXT)

    def para(self, s, size=9.4, gap=9, color=TEXT):
        leading = size * 1.43
        for line in simpleSplit(s, "Body", size, WIDTH - 1):
            self.text(M, self.y, line, size, "Body", color)
            self.y -= leading
        self.y -= gap

    def heading(self, s):
        self.y -= 5
        self.text(M, self.y, s, 12.4, "Bold", INK, limit=WIDTH)
        self.y -= 19

    def note(self, s):
        self.para(s, 8.35, 8, MUTED)

    def box(self, title, s):
        lines = simpleSplit(s, "Body", 9.15, WIDTH - 32)
        h = 34 + 13.2 * len(lines)
        self.rect(M, self.y - h + 9, WIDTH, h, PALE)
        self.rect(M, self.y - h + 9, 2.3, h, TEAL)
        self.text(M + 14, self.y - 7, title, 9.5, "Bold", TEAL)
        for i, line in enumerate(lines):
            self.text(M + 14, self.y - 22 - 13.2 * i, line, 9.15)
        self.y -= h + 8

    def table(self, headers, rows, weights, *, size=8.3, dy=17, align=None, accent=(), gap=14):
        assert len(headers) == len(weights) and all(len(r) == len(headers) for r in rows)
        widths = [WIDTH * w / sum(weights) for w in weights]
        align = align or ["left"] + ["right"] * (len(weights) - 1)
        self.y += 4
        for i, row in enumerate([headers, *rows]):
            self.y -= dy
            if i == 0:
                self.rect(M, self.y, WIDTH, dy, INK)
            elif i % 2 == 0:
                self.rect(M, self.y, WIDTH, dy, "#F3F7F7")
            x = M
            for j, (s, w) in enumerate(zip(row, widths)):
                font = "Bold" if i == 0 or j in accent else "Body"
                color = WHITE if i == 0 else TEAL if j in accent else TEXT
                position = x + 5 if align[j] == "left" else x + w - 5
                self.text(
                    position,
                    self.y + (dy - size) / 2 + 1.6,
                    s,
                    size if i else size - 0.1,
                    font,
                    color,
                    align[j],
                    w - 10,
                )
                x += w
        self.rule(self.y)
        self.y -= gap + 5

    def plot(self, number, maxh=231):
        src, ratio = svg_image(self.src / "figures" / f"figure-{number}.svg")
        h = min(WIDTH * ratio, maxh)
        w = h / ratio
        self.c.drawImage(str(src), M + (WIDTH - w) / 2, self.y - h + 6, width=w, height=h)
        self.y -= h + 9

    def ref(self, t, r, k, stat="estimate"):
        return self.lookup.get((t, r, k, stat), {})

    def status(self, t, r, k):
        code = self.ref(t, r, k).get("status")
        return {
            "match": "Match",
            "different": "Differs",
            "reduced": "Reduced",
            "partial": "Partial",
            "missing": "Missing",
        }.get(code, "-")

    def value(self, t, r, k, stat="estimate", reference=False):
        a = self.ref(t, r, k, stat)
        return (
            str(a.get("published" if reference else "display") or "-")
            .replace("−", "-")
            .replace("not reached", "beyond")
        )

    def both(self, t, r, k):
        return self.value(t, r, k) + " / " + self.value(t, r, k, reference=True)

    def n(self, t, r, k):
        return count(self.ref(t, r, k).get("available"))

    def methods(self, t):
        return list(dict.fromkeys(r["row"] for r in self.raw if int(r["table"]) == t))

    def save(self):
        self.finish()
        self.c.save()
        print(self.page, "pages, remaining bottom margins", self.bottoms)


def main_finding(points, intervals, estimates):
    """Prefer the largest common completed test set at the latest checkpoint."""
    latest = max(points)
    if latest == 80000:
        grid = {r["method"]: r for r in intervals if r["metric"] == "auprc"}
        if "paper-80000" in grid:
            short, final = grid["main-0"], grid["paper-80000"]
            if (
                short["step"] != "4000"
                or short["final"] != "False"
                or final["step"] != "80000"
                or final["final"] != "True"
                or short["cases"] != "7200"
                or final["cases"] != "7200"
                or final["draws"] != "2000"
            ):
                raise ValueError("Unexpected evaluation size in the final comparison")
            for key in ("estimate", "lo", "hi"):
                item = estimates[1, "main-0", "auprc", key]
                if item["coverage"] == "complete" and (
                    item["reduced"] != "False"
                    or item["available"] != final["cases"]
                    or float(item["measured"]) != float(final[key])
                ):
                    raise ValueError("Table 1 and the final AUPRC comparison differ")
            published = estimates[1, "main-0", "auprc", "estimate"]["published"]
            return (
                f"On 7,200 reconstructed datasets, mean AUPRC was {float(short['estimate']):.4f} "
                f"for the reduced fit and {float(final['estimate']):.4f} for the final model "
                f"at 80,000 updates (95% interval {float(final['lo']):.4f} to {float(final['hi']):.4f}). "
                f"Table 1 reports {published}. Both fits used seed zero."
            )
    status = "final" if latest == 80000 else "intermediate"
    if points[latest]["cases"] != points[4000]["cases"]:
        raise ValueError("Different initial sample sizes")
    return (
        f"On the same {int(points[latest]['cases']):,} simulated datasets, the reduced seed-zero fit reached "
        f"{float(points[4000]['estimate']):.4f} mean AUPRC. The {status} Colab checkpoint at {latest:,} updates "
        f"reached {float(points[latest]['estimate']):.4f}. The paper reports 0.754 on 7,200 cases. "
        "The next pages cover the reduced experiment and the effect of sample size."
    )


def overview(r):
    a = load(REF / "render_audit.json")
    assert len(a["pages"]) == 59 and all(p["text_equal"] and not p["changed_pixels"] for p in a["pages"])
    stats = Counter(r.summary["metrics"])
    total = sum(stats.values())
    confirmed = stats["match"]
    complete = confirmed + stats["different"]
    r.start(
        "01   /   Findings",
        "SelectPFN reproduction",
        "Independent implementation and experimental checks of Bin Luo's paper on amortized Bayesian variable selection for sparse nonlinear regression.",
    )
    r.box(
        "The experimental results have not been reproduced exactly.",
        f"Of {total:,} performance entries, {complete:,} have a complete independent evaluation at the requested scale. "
        f"{confirmed:,} agree at the printed precision and {stats['different']:,} differ. Partial grids and reduced schedules are excluded from this count.",
    )
    positions = PROOF / "panels/checkpoint_estimates.csv"
    if positions.is_file() and (OUT.parent / "budget/report/panel_summary.json").is_file():
        points = {
            int(q["step"]): q
            for q in read(positions)
            if q["study"] == "main" and q["group"] == "all" and q["metric"] == "auprc"
        }
        if 4000 in points and len(points) > 1:
            path = positions.with_name("main_intervals.csv")
            r.para(main_finding(points, read(path) if path.is_file() else [], r.lookup))
    r.heading("Three types of evidence")
    r.table(
        ["Evidence", "Extent", "What it establishes"],
        [
            ["Typesetting", "59 of 59 pages", "Identical text and rendered pixels at 144 dpi"],
            ["Reference extraction", "1,465 table entries", "The published targets, including counts"],
            [
                "New experiments",
                f"{sum(int(z['records']) for z in r.coverage):,} records",
                "Measurements from independent data and fits",
            ],
        ],
        [124, 118, 270],
        align=["left", "left", "left"],
        dy=22,
        size=8.65,
    )
    r.para(
        "The reference copy was compiled from the v1 source. It contains the original values and figure files. All new experiments use independently specified seeds, model parameters and random data. Repeated entries, interval endpoints and derived values need not be statistically independent."
    )
    r.heading("Selected numerical checks")
    rows = []
    for label, t, key, metric in (
        ("Main SelectPFN AUPRC", 1, "main-0", "auprc"),
        ("Low-dimensional SelectPFN AUPRC", 3, "main-0", "auprc"),
        ("Main DC-SIS AUPRC", 1, "dc", "auprc"),
        ("Main HSIC-Lasso AUPRC", 1, "hsic", "auprc"),
        ("Low-dimensional LinearPFN AUPRC", 3, "linear", "auprc"),
        ("GP-ARD median-model agreement", 7, "gpard", "agreement"),
        ("C at n = 800, oracle OLS RMSE / noise", 19, "C-800", "ols"),
        ("D at n = 800, oracle OLS RMSE / noise", 19, "D-800", "ols"),
    ):
        rows.append(
            [
                label,
                r.n(t, key, metric),
                r.value(t, key, metric, reference=True),
                r.value(t, key, metric),
                r.status(t, key, metric),
            ]
        )
    r.table(
        ["Experiment", "Cases", "Paper", "New", "Status"],
        rows,
        [239, 56, 65, 66, 79],
        accent=(3,),
        dy=20,
        size=8.65,
    )
    r.heading("Why exact replay remains unresolved")
    r.para(
        "The paper describes a hash over dataset identifiers but omits its implementation. It also omits the fixed weights for design D and several training and baseline choices. The public materials checked contained no author checkpoints or case-level logs. Two printed bounds for the same paired comparison also disagree."
    )
    r.note(
        "The complete ledger includes 1,333 performance entries and 132 counts or denominators. Its status filters distinguish missing, partial and reduced runs. A match verifies only the rounded quantity in that row."
    )


def training(r):
    log = read(PROOF / "training.csv")[-1]
    measured = read(PROOF / "progress.csv")
    samples = [u for u in measured if u["metric"] == "auprc"]
    budget = load(PROOF / "budget.json")
    r.start(
        "02A   /   Training and transfer",
        "Training and hardware checks",
        "The main transformer has 1,885,314 parameters. It first assigns inclusion probabilities, then predicts from the selected inputs. The large version has 9,547,266 parameters.",
    )
    r.table(
        ["Schedule", "Steps across models", "Target cells / update", "Shape limits"],
        [
            ["Paper", count(budget["steps"]), "350,000", "1,000 rows, 500 inputs"],
            ["Compact", count(budget["steps"]), "16,000", "1,000 rows, 500 inputs"],
            ["Short", "52,000", "4,096", "400 rows, 100 inputs"],
            ["Notebook check", "12 per model", "1,600", "100 rows, 20 inputs"],
        ],
        [96, 132, 129, 150],
        dy=18,
    )
    r.note(
        "The first three schedules describe the planned 17-model suite. Shape limits refer to original predictors before pairing. The GP study has its own smaller shapes. The notebook check uses a smaller architecture."
    )
    r.heading("Local compact model")
    r.para(
        f"The compact run processed {count(log['tasks'])} tasks and {count(log['cells'])} feature cells over {count(log['step'])} of 80,000 steps. The separate Colab run on the next page uses the paper's training budget of roughly 28 billion cells for this model."
    )
    h = WIDTH * 3.8 / 11.8
    r.c.drawImage(str(PROOF / "progress.png"), M, r.y - h + 3, width=WIDTH, height=h)
    r.y -= h + 13
    a, b = samples[0], samples[-1]
    r.para(
        f"On the same 48 cases, AUPRC moved from {num(a['mean'])} at step {count(a['step'])} to {num(b['mean'])} at step {count(b['step'])}. The paired change was {float(b['change']):+.3f} with a 95% bootstrap interval of [{num(b['lower'])}, {num(b['upper'])}]. These checks use one replicate of each low-dimensional setting."
    )
    r.heading("Running in Colab")
    r.para(
        "The main notebook defaults to a short check. For a larger run, select a GPU, profile and model, then choose the train stage. Save the exported archive or opt in to Drive storage. Evaluate completed checkpoints before generating the report."
    )
    r.note(
        "Google Colab ran the full notebook check on an NVIDIA A100, with 12 training updates and nine evaluation records. The CPU and GPU data fingerprints agreed. The maximum absolute difference in the two runs’ probabilities was 0.00039. Near-ties affected the rankings."
    )


def paper_training(r):
    path = PROOF / "paper"
    stages = [
        s for s in read(PROOF / "cuda_segments.csv") if s["run"] == "main-0" and s["profile"] == "paper"
    ]
    current = next(
        s for s in read(PROOF / "cuda_runs.csv") if s["run"] == "main-0" and s["profile"] == "paper"
    )
    measured = read(path / "progress.csv")
    samples = {
        k: [a for a in measured if a["metric"] == k]
        for k in ("auprc", "auroc", "tpr", "fdp", "exact", "selected")
    }
    first, last = samples["auprc"][0], samples["auprc"][-1]
    segments = len(stages)
    if int(last["step"]) > int(current["step"]):
        extra = load(PROOF / f"backup-main-0-paper-{last['step']}.json")
        assert int(current["step"]) in extra["earlier_segments_verified"]
        assert all(int(last[k]) == extra[k] for k in ("step", "tasks", "cells"))
        current.update({k: extra[k] for k in ("step", "tasks", "cells", "checkpoint_sha256")})
        current["training_seconds"] = extra["train_seconds"]
        segments += 1
    assert int(last["step"]) <= int(current["step"])

    def hardware(name):
        if "A100" in name:
            return "A100"
        if "RTX PRO 6000" in name:
            return "RTX PRO 6000"
        return name.removeprefix("NVIDIA ").removeprefix("Tesla ")

    devices = list(
        dict.fromkeys(hardware(s["device"]) + " (" + s["precision"].upper() + ")" for s in stages)
    )
    r.start(
        "02B   /   Colab experiment",
        "Paper-scale training on Colab",
        "The 128-channel, six-layer network uses seed zero and fresh simulations with a target of 350,000 cells per update. Verified segments used "
        + ", ".join(devices)
        + ".",
    )
    ratio = int(current["step"]) / int(current["planned"])
    r.box(
        f"{count(current['step'])} of {count(current['planned'])} updates verified ({ratio:.1%})",
        f"Across {segments} Colab segments, the run processed {count(current['tasks'])} tasks and {count(current['cells'])} cells. The trainer recorded {float(current['training_seconds']) / 3600:.2f} GPU hours. This excludes transfers, setup and evaluation.",
    )
    h = WIDTH * 3.8 / 11.8
    r.c.drawImage(str(path / "progress.png"), M, r.y - h + 3, width=WIDTH, height=h)
    r.y -= h + 12
    r.heading("Fixed test panel")
    r.para(
        "One held-out case from each of the 48 low-dimensional settings is scored on CPU in FP32 at several checkpoints. Each change uses the same cases and 2,000 paired bootstrap resamples. The full Table 3 comparison requires 2,400 cases."
    )
    rows = []
    for k, label in (
        ("auprc", "AUPRC"),
        ("auroc", "AUROC"),
        ("tpr", "True positive rate"),
        ("fdp", "False discovery proportion"),
        ("exact", "Exact recovery"),
        ("selected", "Variables selected"),
    ):
        a, b = samples[k][0], samples[k][-1]
        rows.append(
            [
                label,
                num(a["mean"]),
                num(b["mean"]),
                f"{float(b['change']):+.3f}",
                f"[{num(b['lower'])}, {num(b['upper'])}]",
            ]
        )
    r.table(
        ["Metric", f"Step {count(first['step'])}", f"Step {count(last['step'])}", "Change", "95% interval"],
        rows,
        [162, 73, 78, 65, 112],
        accent=(2,),
        dy=18,
        size=8.5,
    )
    r.heading("What the checkpoint audit tests")
    r.para(
        "The local verifier regenerated the sequence of table sizes, task counts, cell counts and learning rates from the initial seed. It checked the optimizer's update counter and moments, finite model parameters and continuity of every previously exported training log."
    )
    if len(devices) > 1:
        r.note(
            f"The most recent segment took {num(stages[-1]['seconds_per_update'])} s per update. Changing GPU, precision or how the batches are split can alter floating-point results, even with the same data and optimizer state."
        )
    elif len(stages) > 1:
        r.note(
            f"The first segment took {num(stages[0]['seconds_per_update'])} s per update. Raising the memory threshold for moving activations to the CPU reduced this to {num(stages[1]['seconds_per_update'])} s in the second segment. The effective batch size and sampled tasks stayed fixed."
        )
    r.note("SHA-256 of the latest training checkpoint   " + current["checkpoint_sha256"])


def identities(r):
    evidence = load(PROOF / "theory.json")
    finite = evidence["finite"]
    swaps = evidence["interleaving"]
    nt = evidence["nontransfer"]
    checks = load(PROOF / "paper/restriction-1889.json")
    a, b = (checks[k]["summary"] for k in ("fp32", "bf16"))
    r.start(
        "14   /   Sections 3 and 4 and Appendix B",
        "Numerical checks of the theory",
        "The following calculations test implications of the mathematical arguments in finite examples. They remain separate from the paper's experimental results. Full definitions and derivations are in docs/technical/theory.md.",
    )
    r.heading("Prediction from the selected inputs")
    r.para(
        f"In a three-variable additive-noise model, enumeration covered {finite['observed_datasets']:,} possible datasets and {finite['restricted_predictions']:,} conditional predictions. Removing excluded columns gave the same probabilities to within {finite['conditional_error']:.1e}. Mixing these predictions by the exact posterior recovered the full predictive law to within {finite['posterior_mixture_error']:.1e}."
    )
    r.para(
        f"The independent main checkpoint at step 1,889 passed an input test over {a['subsets']} subsets. Changing excluded values or appending masked columns preserved the predictive logits bit for bit. All {a['excluded_cells']:,} excluded cells had zero gradients at both precisions."
    )
    r.table(
        ["Maximum absolute difference on CPU", "FP32", "bfloat16"],
        [
            [label, f"{a[k]:.3g}", f"{b[k]:.3g}"]
            for label, k in [
                ("Selection probabilities after column permutation", "selection_column_permutation_max"),
                ("Selection probabilities after row permutation", "selection_row_permutation_max"),
                ("Selection probabilities after padding", "selection_padding_max"),
                ("Prediction after changes to other queries", "other_query_logit_difference"),
                ("Effect of changing padded cell values", "padding_value_logit_difference"),
            ]
        ],
        [317, 90, 90],
        dy=17.5,
        accent=(2,),
        size=8.4,
    )
    r.heading("Log loss and decision cost")
    r.para(
        f"Direct enumeration gave mean log loss {finite['selection_log_loss']:.6f}, equal to the entropy floor {finite['entropy_floor']:.6f} plus expected KL divergence {finite['expected_kl']:.6f} up to rounding. The excess Hamming risk {finite['regret']:.6f} agreed with the disagreement cost. The three successive upper bounds were {finite['twice_margin_restricted_mae']:.6f}, {finite['twice_mae']:.6f} and {finite['sqrt_twice_kl']:.6f}."
    )
    r.heading("Knockoff signs")
    r.para(
        f"For a deliberately order-dependent score, compensating the column permutation gave the required signs in all {swaps['exact']:,} combinations of swaps and orders. A second example averaged over 1,024 fair sign patterns. Its conditional FDR was {swaps['conditional_sign_experiments']['0.1']['fdr']:.4f} at level 0.10 and {swaps['conditional_sign_experiments']['0.2']['fdr']:.4f} at level 0.20."
    )
    r.heading("A fixed truth can have high error despite low average loss")
    r.para(
        f"In a constructed Gaussian regression example, the expected KL divergence fell from {nt[0]['average_kl']:.4f} to {nt[-1]['average_kl']:.4f} as the sample size rose from 25 to 102,400. At the fixed coefficient of one, the chance of disagreeing with the Bayes rule rose from {nt[0]['fixed_truth_disagreement']:.4f} to {nt[-1]['fixed_truth_disagreement']:.4f}."
    )
    r.note(
        "These examples illustrate finite identities and a limitation of a prior average. The experiments alone cannot establish general asymptotic statements or FDR guarantees."
    )


def selection(r):
    r.start(
        "03   /   Tables 1, 2, 15 and 16",
        "Variable selection",
        "The main grid combines four designs, two sample sizes, three feature counts, three correlations and two signal-to-noise ratios. Each setting has 50 replicates, or 10 for TabPFN permutation importance.",
    )
    rows = []
    for m in r.methods(1):
        rows.append(
            [
                pretty(m),
                r.n(1, m, "auprc"),
                r.value(1, m, "auprc", reference=True),
                r.value(1, m, "auprc"),
                r.value(1, m, "auroc"),
                r.value(1, m, "tpr"),
                r.value(1, m, "fdp"),
                r.status(1, m, "auprc"),
            ]
        )
    r.table(
        ["Method", "Cases", "Paper AP", "New AP", "AUROC", "TPR", "FDP", "AP status"],
        rows,
        [132, 47, 62, 54, 51, 46, 46, 64],
        dy=17.6,
        size=8.35,
        accent=(3,),
    )
    r.note(
        "AP is noninterpolated average precision, the AUPRC estimator used here. AUROC, true positive rate and false discovery proportion are new estimates. A dash indicates missing data or a method that only ranks features."
    )
    r.plot(1, 202)
    r.para(
        "Pairwise differences use the same case fingerprints for both methods. Intervals use 2,000 dataset bootstrap samples. Wilcoxon tests with Holm correction are shown in the ledger once the corresponding family is complete.",
        size=9.1,
        gap=5,
    )
    r.note(
        "Partial rows can overrepresent completed conditions. Model names identify the paper comparison. Consult coverage.csv for each actual schedule and training step."
    )


def low_and_real(r):
    r.start(
        "04   /   Tables 3, 12, 13 and 20",
        "Smaller and real datasets",
        "The 20-feature slice keeps all 48 settings. The real-data studies use four OpenML matrices. A case count refers to the new estimate, including any partial result.",
    )
    r.heading("Low dimension")
    rows = [
        [
            pretty(m),
            r.n(3, m, "auprc"),
            r.value(3, m, "auprc", reference=True),
            r.value(3, m, "auprc"),
            r.value(3, m, "tpr"),
            r.value(3, m, "fdp"),
            r.status(3, m, "auprc"),
        ]
        for m in r.methods(3)
    ]
    r.table(
        ["Method", "Cases", "Paper AP", "New AP", "TPR", "FDP", "AP status"],
        rows,
        [127, 55, 69, 67, 55, 55, 73],
        dy=16.5,
        size=8.35,
        accent=(3,),
        gap=11,
    )
    r.heading("Known active variables on real covariates")
    rows = [
        [
            pretty(m),
            r.n(12, m, "auprc"),
            r.value(12, m, "auprc", reference=True),
            r.value(12, m, "auprc"),
            r.value(12, m, "fdp"),
            r.status(12, m, "auprc"),
        ]
        for m in r.methods(12)
    ]
    r.table(
        ["Method", "Cases", "Paper AP", "New AP", "FDP", "AP status"],
        rows,
        [129, 65, 84, 76, 67, 84],
        dy=16.5,
        size=8.35,
        accent=(3,),
        gap=11,
    )
    r.heading("Real outcomes with appended null predictors")
    rows = [
        [
            pretty(m),
            r.n(13, m, "selected"),
            r.value(13, m, "selected"),
            r.value(13, m, "nulls"),
            r.both(13, m, "null_share"),
            r.both(13, m, "tab_ratio"),
        ]
        for m in r.methods(13)
    ]
    r.table(
        ["Method", "Cases", "Selected", "Nulls", "Null fraction", "RMSE ratio"],
        rows,
        [111, 48, 70, 53, 107, 117],
        dy=16.5,
        size=8.35,
        gap=10,
    )
    r.note(
        "The final two columns give new / published values. Prediction ratios use only cases paired with TabPFN. The geometric mean can change substantially when a test value exceeds the scale of its training feature."
    )


def support(r):
    r.start(
        "05   /   Tables 4, 9, 18 and 19",
        "Support and prediction",
        "In each of 18 design and sample-size groups, 540 datasets span dimensions, correlations and noise levels. Oracle OLS fits a linear regression on the true active predictors.",
    )
    rows = []
    for group in r.methods(19):
        design, n = group.split("-")
        rows.append(
            [
                design,
                n,
                r.value(19, group, "ols", reference=True),
                r.value(19, group, "ols"),
                r.value(19, group, "main-0_bma"),
                r.value(19, group, "large_bma"),
                r.value(18, group, "main-0_exact"),
                r.value(18, group, "large_exact"),
            ]
        )
    r.table(
        ["Design", "n", "OLS paper", "OLS new", "BMA", "BMA L", "Exact", "Exact L"],
        rows,
        [58, 42, 79, 73, 62, 64, 62, 66],
        dy=16.5,
        size=8.5,
        accent=(3,),
    )
    r.note(
        "OLS and Bayesian model averaging (BMA) show the geometric mean of dataset RMSE divided by noise SD. Exact gives the fraction of perfectly recovered supports. The last four columns show new values. L marks the larger network."
    )
    sens = load(SENSE / "design_D_65.json")["sensitivity"]["800"]
    r.box(
        "Design D is sensitive to the fixed neural network.",
        f"At n = 800 the OLS ratio is {num(sens['fixed'])} for seed 0. Across 65 fixed networks evaluated on identical data it ranges from {num(sens['min'])} to {num(sens['max'])}. The published {r.value(19, 'D-800', 'ols', reference=True)} lies inside this range. The primary draw stays fixed.",
    )
    r.heading("Prediction relative to TabPFN")
    r.table(
        ["Model", "Paired cases", "BMA / TabPFN", "MPM / oracle", "CRPS"],
        [
            [
                pretty(m),
                r.n(9, m, "bma_tab"),
                r.both(9, m, "bma_tab"),
                r.both(9, m, "mpm_oracle"),
                r.both(9, m, "crps"),
            ]
            for m in r.methods(9)
        ],
        [106, 76, 122, 110, 95],
        dy=19,
    )
    r.note(
        "Paired columns give new / published values. Table 9 averages RMSE within each setting before taking ratios. MPM denotes the median probability model. CRPS evaluates the full predictive distribution."
    )


def interactions(r):
    r.start(
        "06   /   Tables 5 and 6",
        "Interaction-only effects",
        "Design C contains sin(X3 X4). Under independent standard Gaussian inputs, its conditional mean given either input is zero, while its conditional variance depends on that input.",
    )
    r.plot(2, 175)
    r.heading("Training with different interaction-family weights")
    rows = []
    for m in r.methods(6):
        label = (
            f"Weight {int(m.split('-')[1]) / 100:.2f}, seed {m[-1]}"
            if m.startswith("omega-")
            else pretty(m)
        )
        rows.append(
            [
                label,
                r.n(6, m, "auprc"),
                r.both(6, m, "t50_34"),
                r.both(6, m, "det_800"),
                r.both(6, m, "det_1000"),
                r.both(6, m, "auprc"),
            ]
        )
    r.table(
        ["Model", "Cases", "Threshold", "800, SNR 5", "1,000, SNR 20", "AUPRC"],
        rows,
        [124, 46, 99, 77, 87, 83],
        dy=16.5,
        size=8.05,
    )
    r.note(
        "Paired entries give new / published estimates. The threshold is the information index at 50% detection of the interaction variables. Beyond indicates the fitted curve did not reach the threshold on the grid. A dash indicates missing evidence."
    )
    moments = r.detail["moments"]
    est = moments["estimates"]
    r.box(
        "Zero covariance leaves a measurable variance signal.",
        f"In {count(moments['n'])} independent draws, the gap for the sine term was {num(est['sin_gap']['estimate'], 5)}, against {num(est['sin_gap']['analytic'], 5)} analytically. The covariance of X3 squared with Y squared was {num(est['cov_sq_x3_sq_y']['estimate'], 4)}. Its analytic value is {num(est['cov_sq_x3_sq_y']['analytic'], 4)}.",
    )


def seeds(r):
    r.start(
        "07   /   Figure 3 and Table 11",
        "Prior weights and training seeds",
        "The prior-weight sweep has six training sample sizes, five signal-to-noise ratios and 100 replicates. Each fitted network is evaluated on the same 3,000 cases.",
    )
    r.plot(3, 222)
    r.heading("Removing the interaction-only family")
    rows = [
        [pretty(m), *[r.both(5, m, k) for k in ("auprc", "C", "low_C", "hit34", "exact")]]
        for m in r.methods(5)
    ]
    r.table(
        ["Model", "AP overall", "AP on C", "AP on C, p = 20", "Detected", "Exact"],
        rows,
        [92, 83, 81, 104, 75, 74],
        dy=19,
        size=8.15,
    )
    r.note(
        "New / published. Detection and exact support in this comparison use design C at n = 800. The ablation also modifies weak effects and interactions. It does not isolate a single change of prior mass."
    )
    r.heading("Variation across initializations")
    rows = []
    for m in r.methods(11):
        label = f"Seed {m[-1]}" if m.startswith("main") else "Mean"
        rows.append([label, *[r.both(11, m, k) for k in ("auprc", "exact", "C", "ece", "exact_C800")]])
    r.table(
        ["Model", "AP overall", "Exact", "AP on C", "ECE", "C exact, 800"],
        rows,
        [65, 84, 86, 84, 105, 95],
        dy=19,
        size=8.05,
    )
    r.para(
        "Each training seed controls parameter initialization and fresh task draws. Evaluation seeds are held fixed. The seed table aggregates only the same training protocol. A mean requires all three runs."
    )
    r.note(
        "The intervals and standard deviations for each published entry are provided in comparison.csv. Model-specific training counters and checkpoint digests are recorded in coverage.csv."
    )


def gp(r):
    ref = r.detail["gp_truth"]
    r.start(
        "08   /   Table 7 and Appendix B.3",
        "An enumerable GP posterior",
        "The exact benchmark integrates every variable subset and all 27 equally weighted length-scale, signal-variance and noise-variance combinations for each task.",
    )
    r.box(
        "Exact reference computation",
        f"The independent enumeration covers {count(ref['tasks'])} of 2,000 tasks and {count(ref['variables'])} variable probabilities. "
        f"{100 * ref['fraction_ambiguous']:.2f}% of probabilities fall within 0.1 of one half. {100 * ref['no_tie']:.2f}% of tasks contain no such near-ties.",
    )
    r.heading("Agreement and prediction")
    rows = []
    for m in r.methods(7):
        rows.append(
            [
                pretty(m),
                r.n(7, m, "agreement"),
                *[r.both(7, m, k) for k in ("mae", "agreement", "unambiguous", "nll_gap")],
            ]
        )
    r.table(
        ["Method", "Cases", "PIP error", "Agreement", "No ties", "NLL gap"],
        rows,
        [100, 47, 90, 93, 91, 90],
        dy=22,
        size=8.05,
    )
    r.note(
        "New / published. PIP error is the task mean absolute difference. Agreement requires the entire median model to match. No ties restricts the data to tasks with every probability at least 0.1 from one half. GP-ARD has no inclusion probability."
    )
    r.heading("Fitted models compared with the reference")
    models = ["gp-25k", "gp-100k", "gp-large"]
    rows = []
    for m in models:
        item = r.states.get(("gp", m), {})
        g = r.detail["gp"].get(m, {})
        rows.append(
            [
                pretty(m),
                count(item.get("step")),
                count(item.get("tasks")),
                num(g.get("regret"), 4),
                num(g.get("refined"), 4),
                num(g.get("twice_error"), 4),
                r.status(7, m, "agreement"),
            ]
        )
    r.table(
        ["Method", "Steps", "Train tasks", "Regret", "Refined", "2 x MAE", "Status"],
        rows,
        [101, 57, 79, 63, 70, 62, 78],
        dy=21,
        size=8.1,
    )
    r.para(
        "Regret averages twice the distance from one half on variables whose decisions disagree, with zero contribution from agreement. The refined bound counts only errors large enough to cross the threshold. This part pools variables, while Table 7 averages over tasks."
    )
    r.heading("Implementation and uncertainty")
    r.para(
        "The reference likelihood uses the original response units. The small GP network retains its first checkpoint and restarts the optimizer for the second stage. The paper schedule uses 25,000 and 100,000 cumulative updates. The short schedule uses 1,250 and 5,000."
    )
    r.note(
        "Each fit uses 32 independently held-out query rows. The query count and optimizer initialization for GP-ARD were unspecified. The primary GP-ARD fit starts at the square root of the input dimension and selects lengths below 5."
    )


def calibration(r):
    meta = r.detail["meta"]
    audit = r.detail["audit"]
    reliability = read(REF / "figure4_recovery.csv")
    totals = [
        (
            sum(int(z["n"]) for z in reliability if z["model"] == m),
            sum(int(z["active"]) for z in reliability if z["model"] == m),
        )
        for m in ("main-0", "large")
    ]
    assert totals[0] == totals[1]
    total, active = totals[0]
    r.start(
        "09   /   Tables 8, 14 and 17",
        "Calibration and prior checks",
        "Calibration is evaluated on fresh tasks drawn from the meta-prior. This checks how probability forecasts behave under the generator used for training.",
    )
    r.plot(4, 196)
    r.table(
        ["Method", "Tasks", "ECE", "Max. gap", "AUPRC", "Within 0.05"],
        [
            [
                pretty(m),
                r.n(8, m, "ece"),
                *[r.both(8, m, k) for k in ("ece", "deviation", "auprc", "within")],
            ]
            for m in r.methods(8)
        ],
        [100, 52, 96, 95, 84, 83],
        dy=21,
        size=8.05,
    )
    r.note(
        "New / published. Expected calibration error (ECE) uses ten equal-mass bins. The final column counts strata meeting the 0.05 limit out of ten. Figure 4 uses ten fixed-width bins. Support size 10 is assigned to the 4-10 bin."
    )
    r.heading("Recovering the reported sample size")
    r.para(
        f"Subtracting the plotted offsets and inverting the symmetric binomial intervals gives the same totals for both published curves, {total:,} variable-task pairs and {active:,} active variables. Those counts come from the source graphic."
    )
    r.para(
        f"The independent {meta['tasks']:,}-task draw produced {meta['pairs']:,} pairs, of which {meta['strata']['|S|=0']:,} belong to tasks with no active variables. When the initial support is empty, the primary redraw conditions on nonemptiness at fixed inclusion probability with probability 0.9."
    )
    r.box(
        "A label can remain after an interaction vanishes.",
        f"Of {audit['n']:,} non-GP tasks, {audit['affected']} contained a retained label whose only interaction partner was frozen. The paper reported one. Direct interventions verified all {audit['affected']} cases. The observed task rate is {audit['rate']:.7f}.",
    )


def knockoffs(r):
    r.start(
        "10   /   Table 10 and Appendix B.4",
        "Knockoff error control",
        "The same 4,800 synthetic datasets are used with exact Gaussian and estimated second-order knockoffs. Each statistic is evaluated at nominal false discovery rates of 10% and 20%.",
    )
    r.plot(5, 198)
    rows = []
    for group in r.methods(10):
        size, method, name = group.split("-")
        s = "20" if size == "big" else "5-8"
        method = "Known" if method == "exact" else "Fitted"
        rows.append(
            [
                s,
                method,
                pretty(name),
                r.n(10, group, "fdr_10"),
                r.both(10, group, "fdr_10"),
                r.both(10, group, "power_10"),
                r.both(10, group, "fdr_20"),
                r.both(10, group, "power_20"),
            ]
        )
    r.table(
        ["Active", "Cov.", "Statistic", "Cases", "FDR 10", "Power 10", "FDR 20", "Power 20"],
        rows,
        [42, 44, 74, 45, 79, 71, 79, 71],
        align=["left", "left", "left", *(["right"] * 5)],
        dy=17.4,
        size=7.8,
    )
    r.note(
        "New / published. The smaller supports use designs A-D. The 20-variable designs are L20 and B20. FDR is the mean false discovery proportion. Known uses the true covariance. Fitted uses the Ledoit-Wolf estimate."
    )
    r.heading("Swap test")
    sign = r.detail.get("flip", {})
    if sign:
        r.para(
            f"On {sign['n']} tests the maximum discrepancy after swapping originals with their copies and compensating for the evaluation order was {sign['exact']:.4g}. Without compensation it was {sign['naive']:.4g}. Identical inputs are checked bitwise."
        )
    else:
        r.para(
            "Each test swaps a random subset of original-copy pairs and compensates by adjusting the evaluation permutation. The workflow check uses 20 cases. A model-level result requires a corresponding trained network."
        )
    r.note(
        "A correct swap identity tests antisymmetry of the score. It cannot certify the exchangeability of estimated knockoffs or prove FDR control from a finite simulation."
    )
    examples = PROOF / "knockoff_examples.json"
    if examples.is_file():
        case = next(
            (a for a in load(examples) if a["method"] == "lasso" and a["construction"] == "exact"),
            None,
        )
        if case:
            r.para(
                f"At 10%, the threshold requires at least ten selections. With eight or fewer true variables, it can still be reached with false positives. In {case['key']}, Lasso selected {case['true_discoveries']} true and {case['false_discoveries']} false variables at a threshold of {case['threshold']:.5f}. The estimated ratio was {(1 + case['negative_tail']) / case['selected']:.2f} and the realized false discovery proportion was {case['fdp']:.2f}.",
                size=8.95,
                gap=4,
            )


def toy(r):
    r.start(
        "11   /   Appendix B.5 and Figure 6",
        "Exact prior-weight experiment",
        "A six-dimensional model has 64 additive structures and 240 structures with a single interaction. All 304 likelihoods are evaluated for each of 2,100 independently generated datasets.",
    )
    r.plot(6, 202)
    sim = load(SENSE / "toy_bootstrap.json")
    digitized = load(REF / "figure6_refit.json")
    metrics = r.detail["toy"]
    rows = []
    inside = 0
    for v, ref in zip(sim["threshold"], digitized["threshold"]):
        inside += int(v["lower"] <= ref <= v["upper"])
        rows.append(
            [
                f"{v['weight']:.4g}",
                num(v["L"], 3),
                num(ref, 2),
                num(v["t50"], 2),
                f"{v['lower']:.2f} to {v['upper']:.2f}",
                num(v["t50"] - ref, 2),
            ]
        )
    r.table(
        ["Prior mass", "-log mass", "Source t50", "New t50", "New 95% interval", "Change"],
        rows,
        [81, 70, 83, 79, 114, 84],
        size=8.6,
        dy=19,
        accent=(3,),
    )
    r.note(
        f"Source thresholds were recovered from vector markers. New intervals use 2,000 stratified bootstrap replicates with shared cases across the seven weights. {inside} of seven source markers lie within the corresponding intervals."
    )
    r.heading("Comparing the fits")
    r.table(
        ["RMSE", "Printed", "Refit from plot", "Independent"],
        [
            [
                "Square-root correction",
                "0.82",
                num(digitized["heuristic_rmse"], 5),
                num(metrics["heuristic_rmse"], 5),
            ],
            [
                "Free straight line",
                "0.99",
                num(digitized["straight_rmse"], 5),
                num(metrics["straight_rmse"], 5),
            ],
        ],
        [183, 86, 118, 123],
        dy=19,
        accent=(3,),
    )
    r.para(
        f"The independent t50 / (-log mass) ratio fell from {metrics['ratio'][0]:.2f} to {metrics['ratio'][-1]:.2f}. The corresponding source values were {digitized['ratio'][0]:.2f} and {digitized['ratio'][-1]:.2f}. The initial mass is 0.0193275 and each subsequent mass divides it by five."
    )
    r.note(
        "The printed grid bounds leave the intermediate sample sizes, noise levels and seed encoding open. The new simulation used the fixed choices documented in docs/technical/methodology.md."
    )


def coverage(r):
    r.start(
        "12   /   Complete comparison inventory",
        "Coverage by table",
        "Each estimate, confidence limit, standard error, standard deviation, inequality or count is a separate target. This table counts performance entries only. The CSV also records the 132 counts and denominators.",
    )
    names = load(REF / "tables.json")
    rows = []
    for info in names:
        no = info["table"]
        items = [x for x in r.raw if int(x["table"]) == no and x["kind"] == "performance"]
        by = Counter(x["status"] for x in items)
        label = info["label"] if no != 14 else "Training specification"
        rows.append(
            [
                str(no),
                label,
                str(len(items)),
                str(by["match"]),
                str(by["different"]),
                str(by["partial"] + by["reduced"] + by["excess"]),
                str(by["missing"]),
            ]
        )
    r.table(
        ["No.", "Scope", "Total", "Match", "Differ", "Limited", "Missing"],
        rows,
        [35, 178, 53, 58, 56, 60, 65],
        align=["left", "left", *(["right"] * 5)],
        dy=19,
        size=8.4,
    )
    r.note(
        "Limited includes incomplete grids and reduced schedules. Missing indicates no estimate. A match agrees at the reported precision. The training distribution in Table 14 is checked as a design specification."
    )
    r.heading("Reading the companion files")
    r.para(
        "Open the offline report and use the table filters to isolate a method, statistic or status. Its six plots overlay new results on the digitized published values. The corresponding CSV files contain unrounded measurements, sample counts and uncertainty endpoints."
    )
    r.para(
        "The default notebook check exercises training, restart, evaluation and comparison. Its few observations never enter these tables. Performance is measured separately for each architecture, training budget and seed."
    )
    r.note(
        "The primary comparison covers the research runs stored under the chosen results directory. A checkpoint hash in coverage.csv identifies each network. Per-case JSONL files preserve inputs' identifiers and the individual measurements."
    )


def provenance(r):
    r.start(
        "13   /   Provenance and interpretation",
        "What can be verified",
        "The reconstructed manuscript, the arithmetic checks on published figures and the new experiments are stored separately. Only the last group can show independent empirical agreement.",
    )
    r.heading("Manuscript")
    r.para(
        "The 59-page manuscript was typeset from the public v1 source with the original bibliography and vector figures. The build reproduces a list-spacing adjustment on page 56 and reapplies the arXiv imprint on page 1. Text extraction and rendered pixels agree on every page at 144 dpi. The file bytes and metadata differ."
    )
    r.heading("Potential reporting discrepancies")
    r.para(
        "The large model's AUPRC advantage over LinearPFN has a lower confidence bound of 0.053 in Table 20 and 0.054 in the prose. One unrounded value cannot round to both endpoints under a single convention."
    )
    r.para(
        "One affected task in approximately 114,000 gives about 0.00000877 by direct division. The manuscript also gives an approximate rate of 0.000005. The implementation preserves both the count and the printed approximation in its comparison."
    )
    r.para(
        "The support-size strata in Table 17 overlap at ten. The new results assign that value to the 4-10 bin. Hardware-specific time measurements are retained in the run records. They cannot establish an exact RTX 4090 runtime on different hardware."
    )
    r.heading("Public experimental inputs")
    rows = []
    for name, value in r.detail["openml"].items():
        label = {
            "superconduct": "Superconductivity",
            "us_crime": "US crime",
            "tecator": "Tecator",
            "topo_2_1": "Topo 2.1",
        }[name]
        rows.append(
            [
                label,
                str(value["openml"]),
                count(value["n"]),
                str(value["p"]),
                num(value["median_max_abs"], 4),
            ]
        )
    r.table(
        ["Dataset", "OpenML ID", "Rows", "Predictors", "Median max |r|"],
        rows,
        [140, 88, 85, 87, 110],
        dy=21,
    )
    r.note(
        "Median max |r| is the median across predictors of the largest absolute pairwise correlation after cleaning. The four predictor counts reproduce those reported by the author."
    )
    r.heading("Sources and materials")
    for title, url in [
        ("Paper and version record", "https://arxiv.org/abs/2610.21950v1"),
        ("Source archive", "https://arxiv.org/src/2610.21950v1"),
        ("LinearPFN", "https://github.com/schiekiera/LinearPFN"),
        ("TabPFN v2", "https://huggingface.co/Prior-Labs/TabPFN-v2-reg"),
    ]:
        r.text(M, r.y, title, 8.35, "Bold", INK)
        r.text(M + 135, r.y, url, 8.35, "Body", TEAL)
        r.c.linkURL(
            url, (M + 135, r.y - 1, M + 135 + sw(url, "Body", 8.35), r.y + 9), relative=0, thickness=0
        )
        r.y -= 14
    r.y -= 6
    r.note(
        "The versioned model identifiers, data checksums, assumptions, software versions and additional references are recorded in the source package. The cited article remains the author's work."
    )


def host_replication(r):
    log = PROOF / "hosts" / "7698-replayed"
    records = load(log / "snapshot_audit.json")
    by_measure = {(s["study"], s["method"], s["metric"]): s for s in read(log / "differences.csv")}
    qr = load(PROOF / "held_out.json")
    drift = load(PROOF / "hosts/rounded-7698.json")
    r.start(
        "15   /   Cross-platform checks",
        "Repeating the same cases",
        "A fixed snapshot taken at training step 7,698 lets us quantify how software and hardware affect the comparisons. The two hosts were an Apple laptop and a Google Colab runtime.",
    )
    a = records["counters"]
    r.box(
        f"{count(a['records'])} records in the 7,698-step snapshot",
        f"The audit checked {count(a['paired_training_checks'])} repeated training datasets and recalculated "
        f"{count(a['selections_recomputed'])} sets of selection metrics. It verified {count(a['thresholds_recomputed'])} knockoff decisions directly from the saved statistics.",
    )
    r.heading("Independent fits on both hosts")
    results = []
    for (study, method, field), label in (
        (("numerics", "gp", "pip"), "GP inclusion probability"),
        (("numerics", "gp", "log_pred"), "GP log predictive density"),
        (("numerics", "gp", "log_evidence"), "GP log evidence"),
        (("response", "lassonet", "indices"), "LassoNet selected set"),
        (("response", "lassonet", "rmse"), "LassoNet prediction RMSE"),
        (("knockoff", "rf", "fdr_10"), "Forest FDP at 0.10"),
        (("knockoff", "rf", "fdr_20"), "Forest FDP at 0.20"),
        (("knockoff", "rf", "power_20"), "Forest power at 0.20"),
    ):
        entry = by_measure[study, method, field]
        results.append(
            [
                label,
                entry["comparable"],
                entry["identical"],
                f"{float(entry['mean_absolute_difference']):.3g}",
                f"{float(entry['largest_absolute_difference']):.3g}",
            ]
        )
    r.table(
        ["Measure", "Pairs", "Identical", "Mean abs. gap", "Max. abs. gap"],
        results,
        [185, 55, 60, 90, 90],
        dy=18,
    )
    r.note(
        "For vectors, the mean is taken over coordinates within each case and then over cases. The maximum spans all coordinates. A selected set has gap 1 if it differs and 0 otherwise. The forest comparison excludes two records whose input checksums differed."
    )
    r.heading("Where the data checksums differed")
    r.para(
        "Both cases had a single response at a decimal rounding boundary. Rounding just that entry in the opposite direction reconstructed the complete second digest. The proof applies to the recorded ten-decimal data. Unrounded values from the original cloud computation were unavailable."
    )
    r.table(
        ["Case", "Entries", "Index in y", "Local value", "Colab value"],
        [
            [
                "Design A, p = 20" if row["key"].startswith("simulation") else "Knockoffs, L20",
                count(row["entries"]),
                str(row["changes"][0]["position"][0]),
                f"{row['changes'][0]['before']:.10f}",
                f"{row['changes'][0]['after']:.10f}",
            ]
            for row in drift
        ],
        [130, 60, 68, 109, 109],
        dy=20,
    )
    r.note("Indices start at zero. The measured files retain their original SHA-256 fingerprints.")
    r.heading("Held-out rows and oracle regression")
    r.para(
        f"Replaying {count(qr['datasets'])} dataset seeds regenerated {count(qr['test_rows'])} test rows. A separate QR fit on all {count(qr['oracle_cases'])} oracle regressions differed from the original least-squares fit by at most {qr['max_abs_rmse_error']:.3g} in RMSE and {qr['max_abs_ratio_error']:.3g} in the noise-normalized ratio."
    )
    r.note(
        "For early records without stored test hashes, replay verifies the prescribed split. It cannot certify an unsaved historical prediction vector."
    )


def prior_frequencies(r):
    data = load(PROOF / "meta_counts.json")
    values = {a["stratum"]: a for a in read(PROOF / "meta_counts.csv")}
    theory = data["theory_pre_filter"]
    r.start(
        "16   /   Calibration sample",
        "Where the two generators differ",
        "Every calibration dataset contributes one pair per variable. Counting all columns together makes wide datasets more influential. All calculations on this page precede the neural calibration check.",
    )
    a = values["|S|=0"]
    r.box(
        "The empty-support share is smaller in the reconstruction",
        f"Of {data['pairs']:,} new pairs, {int(a['independent_count']):,} came from the {data['empty_tasks']} datasets with no active variables. The published count is {int(a['reference_count']):,} out of {data['reference_pairs']:,} pairs. Both samples have 10,000 datasets.",
    )
    r.heading("Shares of all variable–dataset pairs")
    groups = [
        ("No active variables", "|S|=0"),
        ("1 to 3 active", "|S|=1-3"),
        ("4 to 10 active", "|S|=4-10"),
        ("Over 10 active", "|S|>=10"),
        ("5 to 20 predictors", "p=5-20"),
        ("21 to 100 predictors", "p=21-100"),
        ("101 to 500 predictors", "p=101-500"),
        ("Under 100 rows", "n=<100"),
        ("100 to 299 rows", "n=100-299"),
        ("300 or more rows", "n=>=300"),
    ]
    rows = []
    for label, k in groups:
        v = values[k]
        rows.append(
            [
                label,
                *[f"{100 * float(v[j]):.2f}%" for j in ("independent_fraction", "reference_fraction")],
                f"{100 * float(v['gap']):+.2f}",
                f"[{100 * float(v['gap_lower']):+.2f}, {100 * float(v['gap_upper']):+.2f}]",
            ]
        )
    r.table(
        ["Dataset group", "New", "Paper", "Gap (pp)", "95% range (pp)"],
        rows,
        [155, 72, 72, 70, 113],
        dy=19,
        accent=(1,),
    )
    r.note(
        "Gaps are new minus published shares in percentage points. The ranges use the dataset as the sampling unit and assume independent samples from a common law. The original task-level data are unavailable. The paper labels the last support group as at least 10 despite including 10 in the preceding group. We use disjoint bins."
    )
    r.heading("What happens after an empty draw")
    r.para(
        f"Numerical integration of the beta–binomial distribution gives {100 * theory['initial_pair_null']:.2f}% empty pairs on the first draw. Retaining one in ten empty masks and drawing the rest conditional on a nonempty mask gives {100 * theory['post_redraw_pair_null']:.2f}% before filtering weak effects. This predicts the independent sample closely."
    )
    redraw = {v["initial_draw"]: v for v in read(Path("results/sensitivity/redraw.csv"))}
    variants = [
        ("Conditional at fixed probability", "condition_on_w_primary"),
        ("Force a single variable", "force_one"),
        ("One retry at fixed probability", "single_retry_at_w"),
        ("Repeat the hyperprior draw", "recursive_hyperprior"),
    ]
    r.table(
        ["Sensitivity run", "Empty", "1 to 3", "4 to 10", "Over 10"],
        [
            [
                label,
                *[
                    f"{100 * float(redraw[k][j]):.2f}%"
                    for j in ("null", "one_to_three", "four_to_ten", "more_than_ten")
                ],
            ]
            for label, k in variants
        ],
        [194, 72, 72, 72, 72],
        dy=18,
    )
    r.note(
        "The sensitivity runs share 200,000 initial draws. Only the first convention is used for training. Table 17 alone cannot identify the original implementation."
    )


def spectral_precision(r):
    check = load(PROOF / "gp_spectral.json")
    summary = check["summary"]
    comp = load(PROOF / "gp_precision_gp-25k_1250.json")
    r.start(
        "17   /   Gaussian-process validation",
        "Separating inference from training",
        "A direct numerical calculation can validate the exact posterior on a given dataset. An amortized model must learn that mapping from examples. These two checks isolate different sources of error.",
    )
    r.heading("Two independent posterior calculations")
    r.para(
        f"The primary calculation uses a Cholesky factorization. The check diagonalizes the training kernel and integrates the signal and noise variances in its eigenbasis. It covers {summary['components']:,} mixture components, {summary['variables']} inclusion probabilities and {summary['queries']} test responses. The selected sets agree in all {summary['tests']} cases."
    )
    rows = []
    for p in range(6, 13):
        labels = [v for v in check["cases"] if v["p"] == p]
        rows.append(
            [
                str(p),
                ", ".join(str(v["n"]) for v in labels),
                f"{sum(v['components'] for v in labels):,}",
                *[
                    f"{max(v['errors'][k] for v in labels):.2e}"
                    for k in ("pip", "log_evidence", "log_pred")
                ],
            ]
        )
    r.table(
        ["p", "Rows", "Components", "PIP", "Log evidence", "Log density"],
        rows,
        [28, 70, 91, 80, 96, 92],
        dy=20,
    )
    r.note(
        "The last three columns show maximum absolute differences. We used the first task below 80 training rows for every dimension and the first task with at least 200 rows for each dimension up to eight. No outcome entered the choice."
    )
    r.heading("Precision at an early GP checkpoint")
    r.para(
        f"The reduced run used {comp['step']:,} optimizer updates and 4,096 cells per update at this checkpoint. The same weights and the first {comp['saved']['tasks']} benchmark datasets were used to compare bfloat16 inference on the Mac GPU with float32 on the CPU."
    )
    rows = []
    for label, k in [("GPU, bfloat16", "saved"), ("CPU, float32", "replay")]:
        v = comp[k]
        rows.append(
            [
                label,
                str(v["identical_within_task"]),
                f"{v['median_range']:.2g}",
                f"{v['mean_ap']:.3f}",
                f"{v['mean_mae']:.4f}",
                str(v["selected"]),
            ]
        )
    r.table(
        ["Engine", "All tied", "Median span", "AUPRC", "PIP error", "Selected"],
        rows,
        [111, 69, 87, 73, 71, 71],
        dy=22,
        accent=(3,),
    )
    r.note(
        f"All tied counts datasets with a single score for all variables. Span is the largest score minus the smallest within a dataset. AUPRC is averaged over the {comp['saved']['valid_ap_tasks']} tasks with at least one active and one inactive variable."
    )
    r.box(
        "Removing ties changes ranks more than probabilities",
        f"The mean absolute change in probability is {comp['mean_abs']:.6f}. Both versions select the empty set on every tested task. This diagnostic is excluded from the scheduled GP results in Table 7.",
    )


def posterior_reliability(r):
    results = {v["label"]: v for v in read(PROOF / "gp_reliability.csv")}
    total = results["all"]
    r.start(
        "18   /   Section 5.4.5   /   Exact GP posterior",
        "Calibration depends on the grouping",
        "A posterior can be well calibrated across all tasks and show a systematic gap after conditioning on the true number of active variables. We checked this claim on the enumerated GP tasks.",
    )
    r.box(
        "Pooled activity and uncertainty",
        f"Of {count(total['pairs'])} variables across {count(total['tasks'])} tasks, {100 * float(total['actual']):.2f}% were active. The average posterior was {100 * float(total['posterior']):.2f}%. The Brier score was {num(total['brier'], 4)}, close to the mean posterior variance of {num(total['expected_brier'], 4)}.",
    )

    def show(labels):
        body = []
        for label in labels:
            row = results[label]
            body.append(
                [
                    label,
                    count(row["tasks"]),
                    count(row["pairs"]),
                    num(row["posterior"], 4),
                    num(row["actual"], 4),
                    f"{float(row['gap']):+.4f} [{float(row['lo']):+.4f}, {float(row['hi']):+.4f}]",
                    num(row["deviation"], 4),
                ]
            )
        r.table(
            ["Group", "Tasks", "Variables", "Mean PIP", "Active", "Gap [95% interval]", "Max gap"],
            body,
            [90, 43, 52, 55, 52, 143, 53],
            dy=20,
            size=7.65,
        )

    r.heading("Sample size, dimension and input distribution")
    show(["all", "n < 100", "100 <= n < 200", "n >= 200", "p = 6-8", "p = 9-12", "indep", "ar1"])
    r.note(
        "Gap is the observed active fraction minus the mean posterior inclusion probability. The intervals use 2,000 bootstrap samples of complete tasks, preserving dependence among variables. Max gap is the largest absolute gap among ten equal-count bins."
    )
    r.heading("Conditioning on the true support size s")
    show(["s = 0", "s = 1-3", "s = 4-10", "s > 10"])
    r.para(
        "For an empty support the observed fraction is zero by construction. The posterior still assigns positive probability to a nonempty support because it only sees the data. Conditioning on very large supports reverses the direction of the gap. That group contains only 16 tasks."
    )
    r.note(
        "The cutpoints for n and p partition the smaller GP range. Each grouping covers the same tasks. The intervals are pointwise. These checks are separate from neural calibration on the 10,000 general-prior tasks in Table 17."
    )


def gp_control_differences(r):
    rows = read(PROOF / "gp_controls.csv")
    data = {(a["support"], a["method"], a["metric"]): a for a in rows}

    def metric(m, k, group="all"):
        return data[group, m, k]

    def v(m, k, group="all"):
        return num(metric(m, k, group)["estimate"])

    def interval(m, k):
        x = metric(m, k)
        return f"{num(x['estimate'])} [{num(x['lo'])}, {num(x['hi'])}]"

    r.start(
        "19   /   Table 7   /   Matched controls",
        "How the selected sets differ",
        "An independent calculation recovered all seven DART and GP-ARD entries from the saved probabilities, selected variables and 32 test log densities per task. The full comparison includes 2,000 GP tasks.",
    )
    r.box(
        "Relative to the exact median probability model",
        f"The exact rule selected {v('dart', 'exact_size')} variables on average. DART selected {v('dart', 'selected')} and GP-ARD selected {v('gpard', 'selected')}. Extra variables exceeded missed variables for both methods. This comparison uses the full posterior decision as the reference.",
    )
    r.heading("Paired comparisons with uncertainty")
    body = []
    for k, label in [
        ("agreement", "Set agreement"),
        ("unambiguous", "Away from ties"),
        ("nll_gap", "Log loss gap"),
        ("regret", "Regret"),
        ("spurious", "Extra variables"),
        ("missed", "Missed variables"),
    ]:
        body.append([label, *[interval(m, k) for m in ("dart", "gpard", "gpard-dart")]])
    r.table(
        ["Quantity", "DART", "GP-ARD", "GP-ARD minus DART"], body, [94, 131, 131, 144], size=7.65, dy=20
    )
    r.note(
        f"The intervals use 2,000 resamples of paired tasks. The near-tie restriction retains {count(metric('dart', 'unambiguous')['tasks'])} tasks. Regret is the extra expected Hamming loss per variable, averaged first within each task. A negative log loss difference favors GP-ARD."
    )
    r.heading("Agreement by true support size")
    body = []
    for group in ("null", "1-3", "4-6", "7+"):
        body.append(
            [
                "0" if group == "null" else group,
                count(metric("dart", "agreement", group)["tasks"]),
                v("dart", "exact_size", group),
                v("dart", "selected", group),
                v("gpard", "selected", group),
                v("dart", "agreement", group),
                v("gpard", "agreement", group),
            ]
        )
    r.table(
        ["Active", "Tasks", "Exact size", "DART size", "ARD size", "DART match", "ARD match"],
        body,
        [52, 54, 76, 74, 63, 89, 87],
        size=8,
        dy=19,
    )
    r.note(
        "Active counts the generating variables. Size is the mean number selected. A match requires agreement on every variable in the task."
    )
    r.heading("Independent likelihood and gradient check")
    check = load(PROOF / "gp_ard_check.json")["summary"]
    err = check["max_abs"]
    r.para(
        f"At {check['optimizer_points']} parameter vectors on the same panel of ten tasks, scikit-learn and our likelihood agreed within {err['loss_abs']:.2g}. The largest absolute gradient difference was {err['grad_abs']:.2g}. Evaluating the fitted kernels on {check['queries']} test queries gave a maximum log density difference of {err['log_density_abs']:.2g}."
    )
    r.note(
        "This test checks the objective and predictive distribution at common parameter values. It cannot identify the original optimizer settings."
    )


def control_settings(r):
    a = {(row["method"], row["metric"]): row for row in read(PROOF / "gp_ard.csv")}
    direct = {row["metric"]: row for row in read(PROOF / "gp_ard_standardization.csv")}
    r.start(
        "20   /   Table 7   /   Sensitivity to model settings",
        "Which choices move the GP baseline?",
        "The paper gives the GP-ARD selection threshold of 5. The starting length scale and response preprocessing can also affect the fitted model. We ran five fits on each of the same 2,000 GP datasets.",
    )
    labels = {
        "sqrt_p": "Square root of p",
        "half": "0.5",
        "unit": "1.0",
        "two": "2.0",
        "best_training_likelihood": "Best train fit",
        "unit_standardized": "1.0, std. response",
    }
    body = []
    for k, label in labels.items():
        body.append(
            [label]
            + [
                num(a[k, v]["average"], 4 if v == "agreement" else 3)
                for v in ("agreement", "unambiguous", "nll_gap", "selected", "converged")
            ]
        )
    r.heading("All fits use the same test queries")
    r.table(
        ["Start", "Agreement", "Away from ties", "NLL gap", "Size", "Converged"],
        body,
        [120, 79, 98, 67, 54, 78],
        dy=21,
        size=8.0,
        accent=(1,),
    )
    r.note(
        "The square-root start is the original reconstruction. The best train fit selects the largest training likelihood among the four raw-response fits on each dataset. This adds a selection rule without requiring another fit. Converged is the fraction reporting optimizer success under the 80-iteration limit."
    )
    r.heading("Isolating the response transformation")
    b = direct["agreement"]
    r.para(
        f"With the same initial length scale of 1, centering and rescaling the training response changed agreement by {100 * float(b['estimate']):+.1f} percentage points. The transformed version gained {b['positive']} exact matches and lost {b['negative']}. The remaining {count(b['same'])} cases kept the same match status."
    )
    body = []
    for k, label in [
        ("agreement", "Agreement"),
        ("unambiguous", "Away from ties"),
        ("selected", "Variables selected"),
        ("nll_gap", "NLL gap"),
    ]:
        row = direct[k]
        body.append(
            [
                label,
                count(row["n"]),
                num(row["unit_raw"], 4),
                num(row["unit_standardized"], 4),
                f"{float(row['estimate']):+.4f} [{float(row['lo']):+.4f}, {float(row['hi']):+.4f}]",
            ]
        )
    r.table(
        ["Measure", "Tasks", "Raw", "Standardized", "Change [95% interval]"],
        body,
        [113, 48, 68, 85, 155],
        dy=21,
        size=7.95,
    )
    r.note(
        "Each difference uses the same tasks and 2,000 paired bootstrap resamples. The response transformation uses training observations only. Predictions and variances are returned to the original units before evaluating log loss."
    )
    r.box(
        "A remaining discrepancy",
        "The paper reports 0.271 agreement and 0.117 excess negative log likelihood. None of the tested variants reproduces both. The numerical gradient checks support the objective used here. The original implementation and per-task results are still needed to explain the remaining difference.",
    )


def low_attribution(r):
    observations = read(PROOF / "low_design_contributions.csv")
    by = {(a["method"], a["designs"]): a for a in observations}
    methods = [m for m in r.methods(3) if (m, "ABCD") in by]
    r.start(
        "21   /   Table 3   /   Where results differ",
        "The four designs can offset each other",
        "Every design contributes one quarter of the low-dimensional average. The published means are rounded, so a group’s contribution to the difference is an interval. This page uses methods with all four designs complete.",
    )
    r.heading("New minus published AUPRC, in percentage points")
    r.rect(M, r.y - 1, 15, 4, TEAL)
    r.text(M + 21, r.y - 2, "Designs A through C combined", 8.6)
    r.rect(M + 197, r.y - 1, 15, 4, RUST)
    r.text(M + 218, r.y - 2, "Design D alone", 8.6)
    r.y -= 25
    x0 = M + 104
    x1 = W - M - 14
    extent = max(
        abs(float(by[m, g][k])) * 100
        for m in methods
        for g in ("ABC", "D")
        for k in ("contribution_min", "contribution_max")
    )
    unit = max(1, int(extent / 4) + 1)

    def x(v):
        return x0 + (v + 4 * unit) / (5 * unit) * (x1 - x0)

    if any(float(by[m, g]["contribution_max"]) * 100 > unit for m in methods for g in ("ABC", "D")):
        unit = max(unit, int(extent) + 1)
    for i in range(-4, 2):
        r.text(x(i * unit), r.y, f"{i * unit:+}" if i else "0", 8.1, "Body", MUTED, "center")
        r.rect(
            x(i * unit) - 0.25,
            r.y - len(methods) * 19 - 1,
            0.65 if i else 1,
            len(methods) * 19 - 4,
            LINE if i else INK,
        )
    for m in methods:
        r.y -= 19
        r.text(M, r.y + 4, pretty(m), 8.2, "Body", TEXT, limit=93)
        for g, delta, c in [("ABC", 9, TEAL), ("D", 3, RUST)]:
            row = by[m, g]
            avg = 50 * (float(row["contribution_min"]) + float(row["contribution_max"]))
            r.rect(min(x(0), x(avg)), r.y + delta, abs(x(avg) - x(0)), 4, c)
    r.y -= 12
    r.note(
        "Bars use the midpoint of each feasible contribution range. The ranges below reflect rounding of the overall and design-specific means. They exclude sampling uncertainty."
    )

    def span(m, group):
        a = by[m, group]
        lo, hi = (100 * float(a["contribution_" + s]) for s in ("min", "max"))
        return f"[{lo:+.2f}, {hi:+.2f}]"

    r.table(
        ["Method", "Paper AP", "New AP", "A through C", "D", "Total change"],
        [
            [
                pretty(m),
                r.value(3, m, "auprc", reference=True),
                r.value(3, m, "auprc"),
                span(m, "ABC"),
                span(m, "D"),
                span(m, "ABCD"),
            ]
            for m in methods
        ],
        [90, 53, 47, 105, 95, 98],
        dy=17.5,
        size=7.95,
    )
    r.heading("Two different explanations for a small total gap")
    r.para(
        "For LinearPFN, design D accounts for about 1.54 percentage points of the total increase of 1.65 points. With the public checkpoint fixed, this comparison is particularly sensitive to the undisclosed weights of the data-generating network in D."
    )
    r.para(
        "For Lasso, the gain of about 2.8 points on the D contribution hides a loss of about 3.2 points from designs A through C. For Group-MCP, even removing D leaves a large difference. The unpublished training and scoring choices for that simplified network matter too."
    )
    r.note(
        "Attribution is an arithmetic decomposition. It does not identify which unobserved implementation choice caused a particular difference."
    )


def bart_bootstrap(r):
    a = load(PROOF / "bart_bootstrap.json")
    r.start(
        "22   /   Interval precision",
        "Why the BART limits can move",
        "Table 3 reports perfect sensitivity and a false discovery proportion of 0.700. Both point estimates are identical here. Both endpoints for false discoveries differ in the last printed decimal.",
    )
    r.box(
        "All 20 variables were selected in every case",
        "The false discovery proportion therefore depends only on the active count. The A and B designs each have five active variables, C has six and D has eight. Their equally weighted mean is exactly 0.700.",
    )
    r.heading("Conditional distribution from the measured selections")
    r.table(
        ["Designs", "Cases", "Active", "False discoveries", "False proportion"],
        [
            [label, count(a["false_counts"][str(k)]), str(20 - k), str(k), f"{k / 20:.3f}"]
            for label, k in (("A and B", 15), ("C", 14), ("D", 12))
        ],
        [100, 78, 70, 121, 119],
        dy=20,
    )
    r.para(
        "A bootstrap draw takes 2,400 cases with replacement. Its total false count has a discrete distribution given by raising the one-case probability polynomial to the 2,400th power. Direct convolution gives a bootstrap standard error of 0.00125. No fitted model or resampling seed enters this calculation."
    )
    r.heading("Limiting distribution and finite resampling")

    def endpoints(key, prec=7):
        return [f"{v:.{prec}f}" for v in a[key]]

    r.table(
        ["Source", "Lower endpoint", "Upper endpoint"],
        [
            ["Published interval", *a["printed"]["published"]],
            ["Independent interval, printed", *a["printed"]["observed"]],
            ["Independent interval, before rounding", *endpoints("primary_estimates", 8)],
            ["Percentiles of the full bootstrap distribution", *endpoints("limiting_percentiles", 8)],
            [
                "Central 95% of repeated endpoint estimates",
                *[f"{u:.6f} to {v:.6f}" for u, v in a["marginal_central_95"]],
            ],
        ],
        [235, 129, 129],
        size=8.05,
        dy=19,
    )
    q = a["finite_pair_probability"]
    r.para(
        f"Independent repetitions of the 2,000-resample procedure gave the printed paper pair in {q['even']['published']:.1%} of trials with ties rounded to even and {q['up']['published']:.1%} with ties rounded upward. The pair from this experiment appeared in {q['even']['observed']:.1%} and {q['up']['observed']:.1%}, respectively."
    )
    r.note(
        f"The {count(a['simulated_intervals'])} repetitions used four uniform order statistics and the discrete inverse CDF. Monte Carlo standard errors are at most {100 * a['max_mc_standard_error']:.3f} percentage points. The historical resampling and rounding details remain unknown. Both endpoints retain their original comparison status."
    )


def precision_panel(r):
    root = PROOF / "precision" / "main-0-21543-mlx"
    cpu = load(root / "cpu.json")
    values = {(x["study"], x["p"], x["metric"]): x for x in read(root / "summary.csv")}
    changes = {(x["study"], x["left"], x["right"]): x for x in read(root / "integration.csv")}
    r.start(
        "23   /   Selection diagnostics",
        "Precision and ranking conventions",
        "At step 21,543 the same frozen weights scored one case from each of 144 main settings and 48 low-dimensional settings. These measurements do not count as complete experiments.",
    )
    a = values["main", "all", "auprc"]
    b = changes["main", "fp32_ap", "fp32_linear"]
    r.box(
        "The definition of area had the larger effect",
        f"Mean average precision on the main panel was {float(a['fp32']):.4f} in FP32 and {float(a['bf16']):.4f} in BF16. Integrating straight segments between the same FP32 precision and recall points instead gave {float(b['mean_right']):.4f}.",
    )
    r.heading("Paired changes on the Apple GPU")
    rows = []
    for study, p, label in (
        ("low", "all", "Low, p = 20"),
        ("main", "50", "Main, p = 50"),
        ("main", "200", "Main, p = 200"),
        ("main", "500", "Main, p = 500"),
        ("main", "all", "Main, pooled"),
    ):
        e = values[study, p, "auprc"]
        rows.append(
            [
                label,
                e["datasets"],
                f"{float(e['fp32']):.4f}",
                f"{float(e['bf16']):.4f}",
                f"{float(e['difference']):+.4f}",
                f"[{float(e['lo']):+.5f}, {float(e['hi']):+.5f}]",
                f"{e['changed']} / {count(e['pairs'])}",
            ]
        )
    r.table(
        ["Panel", "Cases", "FP32", "BF16", "Change", "95% interval", "Flips / pairs"],
        rows,
        [90, 40, 52, 52, 55, 115, 81],
        dy=19,
        size=7.95,
    )
    r.note(
        "The intervals use 2,000 paired resamples of the cases. A flip is a change in the decision q > 0.5. Each case contributes one average precision and p variable decisions."
    )
    r.heading("How a score is integrated")
    r.para(
        "Average precision sums the change in recall at each distinct threshold times precision at that threshold. Trapezoidal area averages precision at the two ends of each segment. The paper names AUPRC without specifying the numerical convention. The primary ledger consistently uses average precision."
    )
    rows = []
    for s, label in (("low", "Low"), ("main", "Main")):
        x = changes[s, "fp32_ap", "fp32_linear"]
        tie = values[s, "all", "tied"]
        rows.append(
            [
                label,
                f"{float(x['mean_left']):.4f}",
                f"{float(x['mean_right']):.4f}",
                f"{float(x['difference']):+.4f}",
                f"{float(tie['fp32']):.2%}",
                f"{float(tie['bf16']):.2%}",
            ]
        )
    r.table(
        ["Panel", "AP", "Linear area", "Change", "FP32 tied", "BF16 tied"],
        rows,
        [84, 66, 85, 80, 85, 85],
        dy=20,
    )
    r.note(
        "The last two columns give the mean fraction of variables sharing a score within a dataset. The ranking statistic processes tied variables together. Most of the additional ties in BF16 had little influence on average precision."
    )
    r.heading("FP32 on two backends")
    r.para(
        f"For the same {cpu['cases']} low-dimensional cases, the maximum difference in inclusion probability between PyTorch on CPU and MLX on GPU was {cpu['max_pip_change']:.3g}. The selected variables were identical in every case. The largest average precision difference was {cpu['max_ap_change']:.3g}."
    )


def redraw_checks(r):
    a = load(PROOF / "redraw_law.json")
    values = {v["rule"]: v for v in read(PROOF / "redraw_law.csv")}
    r.start(
        "24   /   Calibration sensitivity",
        "What happens after an empty draw",
        "Table 14 gives a 90% chance of redrawing an empty set. Which random quantities stay fixed on a redraw affects the distribution of support sizes. Table 17 counts all variables in a task together.",
    )
    screen = a["observed_filter"]
    r.box(
        "The weak-effect check did not create an empty task",
        f"In the independent calibration sample it removed {count(screen['frozen'])} labels from {count(screen['tasks_with_freezing'])} of 10,000 tasks. Only {screen['crossed']['10']['tasks']} tasks changed the reported support-size group. All moved from above ten active predictors to ten or fewer.",
    )
    r.heading("Shares of variable and dataset pairs")
    rows = [["Table 17", *[f"{v:.2%}" for v in a["published_shares"]]]]
    for k, label in (
        ("observed_after", "Independent, after screening"),
        ("observed_before", "Independent, before screening"),
        ("positive_same_w", "Positive, same w"),
        ("positive_new_w", "Positive, new w"),
        ("positive_new_hyperparameters", "Positive, all new"),
        ("repeat_new_w", "Repeat, new w"),
        ("repeat_new_hyperparameters", "Repeat, all new"),
        ("once_new_w", "Once, new w"),
        ("once_new_hyperparameters", "Once, all new"),
    ):
        rows.append(
            [
                label,
                *[
                    f"{float(values[k][col]):.2%}"
                    for col in ("pair_empty", "pair_1_3", "pair_4_10", "pair_11_40")
                ],
            ]
        )
    r.table(
        ["Distribution", "Empty", "1 to 3", "4 to 10", "11 to 40"],
        rows,
        [197, 72, 72, 72, 72],
        dy=18,
        size=8.05,
    )
    r.note(
        "The final column uses a disjoint interpretation of the printed support labels. The labels for the last two groups overlap at ten in the paper. All hypothetical rules are calculated before screening."
    )
    r.heading("Three possible stopping rules")
    r.para(
        "Positive means that, once rejected, the empty set is replaced by a nonempty one. Repeat applies the same 90% rejection probability to every empty draw. Once permits exactly one additional draw after rejection. A new w uses the same beta parameters. All new resamples the two sparsity parameters as well. The dimension p remains fixed."
    )
    r.para(
        f"The reconstruction uses a positive redraw at the original inclusion probability w. Its check uses {count(a['conditional_trials'])} independent mask simulations. The other six rules integrate the beta-binomial distribution over both log-uniform hyperparameters and all 496 possible dimensions. None recovers the complete reported distribution."
    )
    r.note(
        f"The maximum difference from a second beta-binomial implementation was {a['betabinom_max_gap']:.2g}. These sensitivity calculations do not replace the training distribution or any primary result."
    )


def likelihood_path(r):
    folder = PROOF / "panels"
    completed = {z["panel"] for z in read(folder / "sensitivity_status.csv") if z["complete"] == "True"}
    selected = "ard_extended" if "ard_extended" in completed else "ard_path"
    panel = read(folder / (selected + ".csv"))
    lookup = {(z["p"], int(z["cap"]), z["metric"]): z for z in panel}
    steps = sorted({int(z["cap"]) for z in panel})

    def rec(k, m, p="all"):
        return lookup[p, k, m]

    def val(k, m, p="all"):
        return float(rec(k, m, p)["mean"])

    final = max(steps)
    total = rec(80, "auprc")["cases"]
    r.start(
        "25   /   Table 1   /   Optimizer checks",
        "What does a longer GP fit change?",
        f"On {r.n(1, 'gpard', 'auprc')} main datasets, mean average precision was {r.value(1, 'gpard', 'auprc')} against {r.value(1, 'gpard', 'auprc', reference=True)} in Table 1. We kept the original 80-iteration estimate and followed the optimization on one replicate per setting.",
    )
    r.heading(f"Paired optimization trajectories on {total} datasets")
    data = []
    for k in steps:
        data.append(
            [
                count(k),
                f"{val(k, 'nll'):.1f}",
                num(val(k, "auprc")),
                num(val(k, "trapezoid")),
                num(val(k, "auroc")),
                f"{val(k, 'boundary'):.1f}",
                f"{val(k, 'converged'):.1%}",
            ]
        )
    r.table(
        ["Limit", "Train NLL", "AP", "Trap. PR", "AUROC", "At bound", "Converged"],
        data,
        [60, 79, 51, 71, 61, 72, 93],
        dy=19,
        accent=(2, 6),
    )
    r.note(
        "Every row uses the same optimizer paths up to the stated maximum. Earlier final solutions are carried forward. NLL is the training negative log marginal likelihood, summed per dataset. At bound counts length scales at the upper limit of 1,000. Convergence is the fraction with an optimizer success flag."
    )
    r.heading(f"Change in average precision from 80 to {count(final)} iterations")
    data = []
    for p in ("50", "200", "500", "all"):
        item = rec(final, "auprc", p)
        data.append(
            [
                p if p != "all" else "All",
                item["cases"],
                num(val(80, "auprc", p)),
                num(val(final, "auprc", p)),
                f"{float(item['change']):+.4f}",
                f"[{float(item['lo']):+.4f}, {float(item['hi']):+.4f}]",
            ]
        )
    r.table(
        ["Columns", "Cases", "At 80", f"At {count(final)}", "Change", "95% paired interval"],
        data,
        [75, 54, 68, 67, 71, 154],
        dy=19,
        accent=(4,),
    )
    r.note(
        "Intervals resample paired differences across settings. They describe this diagnostic panel. The full primary analysis averages over 50 replicates per setting."
    )
    r.box(
        "Likelihood and variable ranking",
        f"From 80 to {count(final)} iterations, the average training criterion changed by {float(rec(final, 'nll')['change']):+.2f}. The corresponding AUROC change was {float(rec(final, 'auroc')['change']):+.4f}. The panel reproduces both original ranking scores at step 80 on all {total} datasets to within 10⁻¹².",
    )
    r.para(
        "AP weights precision by changes in recall. The trapezoidal area gives a second convention for the same scores. These choices matter when many weak predictors have ties. The manuscript ranks by inverse length scale and omits the optimizer tolerance and iteration limit."
    )


def tree_panel(r):
    src = read(PROOF / "panels/gp_dart_sizes.csv")
    lookup = {(int(z["trees"]), z["metric"]): z for z in src}
    n = lookup[200, "agreement"]["n"]
    clear = lookup[200, "unambiguous"]["n"]
    final = int(n) == 2000

    def val(t, m):
        return num(lookup[t, m]["average"], 4 if m == "agreement" else 3)

    r.start(
        "26   /   Table 7   /   Number of trees",
        "DART depends on the ensemble size",
        f"We repeated {count(n)} of 2,000 GP tasks with 50, 100 and 200 trees. The same seeds, train and test data, 100 burn-in iterations and 1,000 posterior draws were used throughout.",
    )
    r.heading("Comparison with the enumerated posterior")
    metrics = ("mae", "agreement", "unambiguous", "nll_gap")
    values = [[str(t), *[val(t, m) for m in metrics]] for t in (50, 100, 200)]
    values.append(["Paper", *[r.value(7, "dart", m, reference=True) for m in metrics]])
    r.table(
        ["Trees", "PIP error", "Agreement", "Away from ties", "NLL gap"],
        values,
        [82, 90, 103, 127, 83],
        dy=22,
        accent=(2,),
    )
    r.note(
        f"Agreement requires an exact match to the posterior median model. The restricted column uses {count(clear)} tasks where every posterior inclusion probability differs from 0.5 by at least 0.1. The NLL gap averages over 32 held-out queries per task."
    )
    r.heading("Paired changes from the 200-tree reconstruction")
    changes = []
    for label, m in zip(("PIP error", "Agreement", "Away from ties", "NLL gap"), metrics):

        def ci(t):
            d = lookup[t, m]
            return f"{float(d['change']):+.4f}   [{float(d['lo']):+.4f}, {float(d['hi']):+.4f}]"

        changes.append([label, ci(50), ci(100)])
    r.table(
        ["Measure", "50 trees, 95% interval", "100 trees, 95% interval"],
        changes,
        [110, 189, 189],
        dy=19,
        size=8.05,
    )
    r.heading("Mean distance from the posterior median model")
    values = [
        [str(t), *[val(t, m) for m in ("selected", "missed", "spurious", "regret")]] for t in (50, 100, 200)
    ]
    r.table(
        ["Trees", "Selected", "Missing", "Additional", "Regret"],
        values,
        [82, 99, 99, 108, 97],
        dy=18,
        accent=(4,),
    )
    r.note(
        "Missing and additional variables are measured relative to the exact posterior threshold rule. Regret weights each disagreement by the posterior margin and divides by the predictor count."
    )
    if final:
        hits = round(float(lookup[100, "agreement"]["average"]) * int(n))
        if hits == 313:
            r.para(
                "At 100 trees the selected set agreed on 313 of 2,000 tasks. The exact fraction 0.1565 is halfway between 0.156 and 0.157. Even rounding this one number toward the paper leaves discrepancies in all three other measures."
            )
    r.box(
        "Interpretation" if final else "Interim comparison",
        (
            "All 2,000 tasks were evaluated in each configuration. "
            if final
            else "These comparisons are partial. "
        )
        + "The manuscript specifies sparse BART and the definition of its inclusion probabilities. It leaves the tree count open. The primary table keeps the installed package default of 200 even if a different value gives a closer match.",
    )


def neural_panel(r):
    summary = read(PROOF / "panels/neural_summary.csv")
    lut = {(z["study"], z["variant"], z["metric"]): z for z in summary}
    n1, n2 = [lut[s, "group", "auprc"]["n"] for s in ("low", "main")]
    r.start(
        "27   /   Tables 1 and 3   /   Neural controls",
        "How much can architecture matter?",
        f"We refit both original baselines and three variants on matched inputs. The panel covers {n1} of 48 low-dimensional settings and {n2} of 144 main settings, each with a single replicate.",
    )
    variants = {
        "group": "Group-MCP",
        "group_deep": "Two-layer group",
        "sparse": "Sparse BNN",
        "spike_direct": "Tanh, direct",
        "spike_scaled": "Tanh, scaled",
    }
    for s, heading in (("low", "Twenty predictors"), ("main", "Main study, 50 to 500 predictors")):
        r.heading(heading)
        body = []
        for v, name in variants.items():
            entry = lut[s, v, "auprc"]
            ci = (
                "Reference"
                if v == entry["primary"]
                else f"{float(entry['delta']):+.3f}  [{float(entry['lower']):+.3f}, {float(entry['upper']):+.3f}]"
            )
            body.append(
                [
                    name,
                    num(entry["mean"]),
                    ci,
                    *[
                        num(lut[s, v, m]["mean"], 2 if m == "selected" else 3)
                        for m in ("tpr", "fdp", "selected")
                    ],
                ]
            )
        r.table(
            ["Model", "AP", "AP change and 95% interval", "TPR", "FDP", "Size"],
            body,
            [117, 46, 177, 49, 49, 52],
            dy=18,
            accent=(1, 3),
            size=7.8,
        )
    r.note(
        "AP is average precision. TPR is the proportion of active coordinates recovered. FDP is the fraction of selected coordinates that were inactive, set to zero for an empty selection. Size counts selected predictors. The intervals resample paired settings."
    )
    r.heading("Changes made for these comparisons")
    r.para(
        "The group alternative uses two hidden layers of 10 and 5 units. It keeps the original validation split and follows a sequence of ten MCP penalties. The two sparse alternatives use tanh layers of widths 6, 4 and 3 with 4,000 full-data epochs per inclusion setting."
    )
    r.para(
        "The direct version uses fixed prior variance endpoints. The scaled version multiplies both variances by 10,000 divided by the number of fitting rows. This controls the relative weight of the prior as sample size changes."
    )
    r.box(
        "Scope of the diagnostic",
        "The reference fits repeat the measured rankings and selections on the same inputs. The variants implement other plausible choices for missing architecture and training details. No alternative enters the primary comparison or determines the winner of any table.",
    )


def c_moments(r):
    folder = PROOF / "panels"
    z = {(int(a["p"]), float(a["rho"])): a for a in read(folder / "design_c_linear.csv")}
    second = {a["moment"]: a for a in read(folder / "design_c_quadratic.csv")}
    total = sum(int(a["cases"]) for a in z.values())
    first = second["sine_squared_observed"]
    r.start(
        "28   /   Section 5.4 and Appendix B.5   /   Design C",
        "What can a single predictor reveal?",
        f"We checked the two sine coordinates on {count(total)} distinct design C tasks. The distinction between linear covariance and statistical dependence matters when interpreting the interaction experiment.",
    )
    r.heading("Correlation can create a linear association")
    r.para(
        "Reverse the sign of all Gaussian inputs. The product and sine terms stay fixed. Only the threshold term changes, and its contribution to the covariance with a coordinate is half that coordinate’s correlation with the sixth active predictor. In the AR(1) design this is half the correlation parameter raised to the distance between their columns."
    )
    r.table(
        ["Inputs", "Correlation", "Cases", "Random positions", "Actual positions", "Sample"],
        [
            [
                str(p),
                f"{rho:.1f}",
                a["cases"],
                num(a["placement"], 4),
                num(a["fixed_indices"], 4),
                num(a["observed"], 4),
            ]
            for (p, rho), a in sorted(z.items())
            if rho
        ],
        [52, 79, 56, 113, 106, 65],
        dy=17,
        accent=(4, 5),
        size=8.05,
    )
    r.note(
        "Covariance with the response, averaged over the third and fourth active predictors. The two theoretical columns integrate over all possible positions or condition on the positions drawn. Sample uses the observed, noisy responses. Independent settings have zero population covariance."
    )
    r.heading("Dependence remains under independence of the inputs")
    r.para(
        "Given a third predictor value x, the sine term has variance (1 − exp(−2x²)) / 2. A change in the conditional variance is a marginal association even when the conditional mean is flat."
    )

    def line(name, k):
        a = second[k]
        return [name, num(a["expected"], 4), num(a["observed"], 4), num(a["residual_se"], 4)]

    r.table(
        ["Second moment", "Expected", "Measured", "SE of difference"],
        [
            line("Sine inputs and squared signal", "sine_squared_mean"),
            line("Sine inputs and squared response", "sine_squared_observed"),
            line("Threshold and squared response", "threshold_observed"),
        ],
        [214, 79, 80, 113],
        dy=19,
        accent=(2,),
    )
    r.note(
        f"Covariances with the centered squared input or threshold indicator, on {count(first['cases'])} independent-input tasks with {count(first['rows'])} rows. The expected values include the finite-sample correction for task-specific noise variance. Standard errors are calculated across tasks."
    )
    r.box(
        "Implication for the paper",
        "The independent sweep still tests detection of variables without a linear association. The correlated support grid includes placements with a nonzero linear association. Neither conclusion changes any measured detection rate. docs/technical/theory.md gives the derivation and the noise correction.",
    )


def reduced_omega(r):
    path = PROOF.parent / "short"
    values = read(path / "omega_diagnostic.csv")
    if any(row["full_schedule"] != "False" for row in values):
        raise ValueError("This page describes the reduced schedule only")
    r.start(
        "29   /   Table 6   /   Reduced training only",
        "Can the short runs detect interactions?",
        "Each row summarizes the same 3,000 design C datasets at 50 predictors. The training budget was reduced to 2,000 updates with a target of 4,096 cells, compared with 40,000 updates and about 350,000 cells in the full reconstruction.",
    )
    r.heading("Effect of the interaction-only component")
    data = []
    for z in values:
        data.append(
            [
                num(z["omega"], 2),
                z["seed"],
                count(z["tasks"]),
                num(z["auprc"]),
                num(z["hit34"]),
                num(z["selected"]),
                num(z["pair_auc"]),
                num(z["pair_ties"]),
            ]
        )
    r.table(
        ["Weight", "Seed", "Tasks", "AP", "Hit rate", "Size", "Pair AUC", "Tied"],
        data,
        [60, 42, 71, 53, 64, 58, 75, 60],
        dy=15.5 if len(values) >= 7 else 18,
        accent=(3, 4),
        size=8.05,
    )
    r.note(
        "Each training task is a simulated dataset. AP uses all 50 variables. Hit rate averages the two sine coordinates at the original 0.5 threshold. Size counts selected predictors. The last two columns compare the two sine coordinates with the 44 inactive ones, giving ties half credit for AUC."
    )
    r.heading("Probabilities before thresholding")
    data = []
    for z in values:
        data.append(
            [
                f"{num(z['omega'], 2)}   /   {z['seed']}",
                num(z["pair_pip"], 5),
                num(z["null_pip"], 5),
                f"{float(z['pair_advantage']):+.5f}",
                num(z["strong_pip"], 5),
                num(z["maximum"], 5),
            ]
        )
    r.table(
        ["Weight / seed", "Sine pair", "Inactive", "Difference", "Sixth input", "Maximum"],
        data,
        [106, 74, 73, 80, 83, 75],
        dy=15 if len(values) >= 7 else 17,
        accent=(3,),
        size=8.1,
    )
    r.note(
        "Entries average probabilities across datasets. The maximum is taken within each dataset first. The sixth input appears in the threshold interaction and has a nonzero marginal covariance with the response."
    )
    contrast = path / "omega_contrasts.csv"
    if contrast.exists():
        ap_changes = {z["model"]: z for z in read(contrast) if z["metric"] == "auprc"}
        ending = ap_changes.get("omega-30-0")
        if ending:
            repeat = ap_changes.get("omega-30-1")
            seed_effect = ""
            if repeat:
                seed_effect = (
                    f" At weight 0.30, changing the seed from zero to one shifted average precision by "
                    f"{float(repeat['estimate']):+.4f}. The interval for the weight change excludes this "
                    "source of variation."
                )
            r.para(
                f"At seed zero, raising the interaction weight from 0 to 0.30 changed average precision by {float(ending['estimate']):+.4f}. The paired 95% interval [{num(ending['lo'], 4)}, {num(ending['hi'], 4)}] resamples datasets with both fitted models fixed."
                + seed_effect
            )
    if all(float(z["selected"]) == 0 for z in values):
        findings = "No predictor crossed the threshold in any run shown. A threshold for 50% detection cannot be estimated from these decisions."
    else:
        findings = "The separate short-run report compares detection rates and thresholds on each completed evaluation grid."
    r.box(
        "Why these results stay separate",
        findings
        + " The runs test the training and evaluation procedure. They do not establish numerical agreement with the 40,000-update fits.",
    )


def costs_by_source(r):
    summary = read(r.src / "response_components.csv")
    details = read(r.src / "response_breakdown.csv")
    table = {(z["method"], z["source"]): z for z in summary}
    full = {z["method"]: z for z in details if z["source"] == "all"}
    methods = [
        m for m in ("main-0", "large", "lassonet", "bart", "dart", "lasso", "scad", "group") if m in full
    ]
    r.start(
        "30   /   Section 6.2   /   Table 13",
        "Where does the prediction gap arise?",
        "Each method below has predictions for the same 350 real-response datasets as the eight-estimator TabPFN reference. We matched the training splits and checked the selected indices. The original reference logs omit test fingerprints.",
    )
    r.heading("Held-out RMSE divided by TabPFN RMSE")
    body = []
    for m in methods:
        body.append(
            [
                pretty(m),
                *[
                    num(table[m, k]["source_ratio"])
                    for k in ("superconduct", "us_crime", "tecator", "topo_2_1")
                ],
                num(full[m]["ratio"]),
                r.value(13, m, "tab_ratio", reference=True),
            ]
        )
    r.table(
        ["Model", "Supercond.", "Crime", "Tecator", "Topo 2.1", "All", "Paper"],
        body,
        [113, 78, 59, 61, 65, 56, 56],
        dy=18,
        size=7.65,
        accent=(5,),
    )
    r.note(
        "The combined ratio is a geometric mean over individual datasets. There are 100 cases each for superconductivity, crime and topography, and 50 for Tecator. Dividing the two overall mean errors would give a different result."
    )
    r.heading("Contribution of Tecator to the overall log ratio")
    rows = []
    for m in methods:
        x = table[m, "tecator"]
        b = full[m]
        rows.append(
            [
                pretty(m),
                f"{float(x['log_share']):.1%}" if x["log_share"] else "—",
                num(x["without_source"]),
                num(b["selected"], 1),
                num(b["null_share"]),
                f"{float(b['zero']):.1%}",
            ]
        )
    r.table(
        ["Model", "Share", "Other sources", "Size", "Null fraction", "Empty"],
        rows,
        [113, 63, 97, 54, 94, 67],
        dy=18,
        size=7.75,
        accent=(1, 2),
    )
    r.note(
        "Share is the sum of log ratios on Tecator divided by the sum over all four sources. Other sources gives the geometric ratio across the other 300 datasets. Size, null fraction and the proportion of empty selections use the complete grid. An empty set contributes zero to the mean null fraction."
    )
    scope = "The paper discusses Tecator specifically for the learned models. The same decomposition is shown for each completed method."
    if "main-0" in full:
        x = table["main-0", "tecator"]
        scope = f"Tecator accounts for {float(x['log_share']):.1%} of the log ratio for the main SelectPFN model. The geometric ratio changes from {num(full['main-0']['ratio'])} to {num(x['without_source'])} when Tecator is set aside for this diagnostic."
    r.box(
        "How to interpret this decomposition",
        scope
        + " A contribution can be negative when a method has lower error than the reference on one source. Every dataset remains in Table 13.",
    )


def shortened_gp(r):
    source = PROOF.parent / "short"
    coverage = {z["method"]: z for z in read(source / "coverage.csv") if z["study"] == "gp"}
    estimates = {
        (z["row"], z["metric"]): z
        for z in read(source / "comparison.csv")
        if z["table"] == "7" and z["statistic"] == "estimate"
    }
    runs = ("gp-25k", "gp-100k")
    r.start(
        "31   /   Table 7   /   Reduced training only",
        "What the small GP run learned",
        "The training schedule used 5% of the updates and a target of 4,096 cells per update. Each checkpoint was evaluated on the same 2,000 GP tasks, with 32 query rows and 64 draws per task.",
    )
    r.heading("Exact posterior as the reference")
    body = []
    for name in runs:
        z = coverage[name]
        assert z["records"] == z["expected"] == "2000" and z["full_schedule"] == "False"
        assert all(
            estimates[name, k]["status"] == "reduced"
            for k in ("mae", "agreement", "unambiguous", "nll_gap")
        )
        body.append(
            [
                count(z["step"]),
                count(z["tasks"]),
                count(z["cells"]),
                *[
                    num(estimates[name, k]["measured"], 4)
                    for k in ("mae", "agreement", "unambiguous", "nll_gap")
                ],
            ]
        )
    r.table(
        ["Updates", "Training tasks", "Cells", "PIP error", "Agreement", "Clear", "NLL gap"],
        body,
        [62, 85, 80, 65, 75, 59, 64],
        dy=21,
        accent=(3, 4),
        size=7.95,
    )
    r.note(
        "PIP error averages absolute marginal probability differences within each dataset. Agreement requires an identical selected set. Clear excludes any task with a probability closer than 0.1 to the threshold. NLL gap measures excess negative log density in nats per query."
    )
    r.heading("An empty selection can match the exact decision")
    r.para(
        "In both runs the estimated probabilities stayed below 0.5 throughout the 2,000 tasks. The exact model selected the empty set on 378 tasks. This accounts for every agreement in these two rows. A lower predictive loss at the second checkpoint did not yield any new selections."
    )
    r.heading("Effect of numerical precision on 128 tasks")
    body = []
    for name in runs:
        z = coverage[name]
        a = load(PROOF / f"gp_precision_{name}_{z['step']}.json")
        assert a["sha256"] == z["sha256"] and a["saved"]["tasks"] == 128
        body.append(
            [
                count(z["step"]),
                count(a["saved"]["identical_within_task"]),
                count(a["replay"]["identical_within_task"]),
                num(a["max_abs"], 6),
                count(a["changed_mpm"]),
                num(a["saved"]["mean_ap"]),
                num(a["replay"]["mean_ap"]),
            ]
        )
    r.table(
        ["Updates", "Ties BF16", "Ties FP32", "Max change", "Set changes", "AP BF16", "AP FP32"],
        body,
        [60, 69, 67, 81, 79, 67, 67],
        dy=21,
        accent=(4,),
        size=7.8,
    )
    r.note(
        "Each tie count is the number of tasks with identical scores for every variable. AP is average precision on the 112 cases with both relevant and irrelevant predictors. BF16 used Apple Metal. FP32 used the CPU with the same weights."
    )
    r.heading("Why ranking changed while selections stayed fixed")
    r.para(
        "The largest change in an inclusion probability was less than 0.0007. All probabilities in this panel remained well below the 0.5 selection threshold. Within a dataset the scores were so close together that rounding could erase their ordering. Average precision depends on this ordering, even when the selected set stays empty."
    )
    r.note(
        "These comparisons vary both the arithmetic and the execution device. They describe the combined effect for these two implementations. The AP values are diagnostics for the 128-task panel and are excluded from Table 7."
    )
    r.box(
        "Why the original comparison needs its own run",
        "The smaller schedule tested sampling, posterior calculations and the GP optimizer restart. Its probability estimates clustered near the prior inclusion rate of one third. The main comparison counts only checkpoints that completed the paper schedule.",
    )


def posterior_mixtures(r):
    path = PROOF / "panels"
    exact = {(row["subgroup"], row["metric"]): row for row in read(path / "gp_mixtures.csv")}
    total = int(exact["all", "total_variation"]["count"])
    r.start(
        "32   /   Appendix B.3   /   Additional check",
        "What does independent sampling cost?",
        f"We recomputed the joint posterior over all supports for {count(total)} of 2,000 GP tasks. The predictive density given a support integrates the same 27 kernel and noise settings throughout.",
    )
    r.heading("Exact posterior and independent variables with the same marginals")
    body = []
    for key, label in (("all", "All tasks"), ("near", "Near threshold"), ("clear", "Clear")):
        if (key, "total_variation") not in exact:
            continue
        body.append(
            [
                label,
                count(exact[key, "total_variation"]["count"]),
                *[
                    num(exact[key, m]["mean"], 5)
                    for m in (
                        "total_variation",
                        "dependence_nats",
                        "product_gap",
                        "product64_gap",
                        "median_gap",
                    )
                ],
            ]
        )
    r.table(
        ["Group", "Tasks", "TV", "KL", "Product", "64 draws", "Median"],
        body,
        [101, 49, 61, 65, 70, 72, 72],
        dy=20,
        accent=(4,),
        size=7.9,
    )
    r.note(
        "TV is total variation distance. KL is the divergence in nats from the joint posterior to the product of its marginals. The last three columns give excess log loss per query for the full product mixture, 64 draws from it and the median probability model. Near means at least one exact inclusion probability lies within 0.1 of 0.5."
    )
    r.heading("Separating the predictive loss")
    body = []
    order = {
        "short_25k": 0,
        "short_100k": 1,
        "budget_25k": 2,
        "budget_100k": 3,
        "budget_large": 4,
        "paper_25k": 5,
        "paper_100k": 6,
    }
    for fname in sorted(path.glob("mixture_*.csv"), key=lambda p: order.get(p.stem[8:], 4)):
        rows = {a["metric"]: a for a in read(fname) if a["subgroup"] == "all"}
        label = fname.stem.replace("mixture_", "").replace("_", " ")
        label = {
            "short 25k": "Short 1,250",
            "short 100k": "Short 5,000",
            "budget 25k": "Budget 1,250",
            "budget 100k": "Budget 5,000",
            "budget large": "Large 4,000",
            "paper 25k": "Paper 25,000",
            "paper 100k": "Paper 100,000",
        }.get(label, label)
        body.append(
            [
                label,
                count(rows["total"]["count"]),
                *[
                    num(rows[k]["mean"], 5)
                    for k in ("dependence", "pip_error", "sampling", "prediction_head", "total")
                ],
            ]
        )
    if body:
        r.table(
            ["Updates", "Tasks", "Product", "PIP error", "Sampling", "Prediction", "Total"],
            body,
            [90, 50, 67, 69, 70, 79, 65],
            dy=17,
            accent=(6,),
            size=7.65,
        )
    r.para(
        "Start with the exact posterior mixture. Replace its support distribution by independent draws with the same marginals. Substitute the learned marginal probabilities. Approximate that mixture with the 64 masks used by the network. Finally substitute the network's density given each mask."
    )
    r.note(
        "All four contributions are changes in log loss, in nats per query. PIP error is the change from substituting estimated inclusion probabilities. The contributions sum to the gap on the listed tasks. Individual terms can be negative on a finite sample."
    )
    r.heading("Uncertainty in the effect of changing the support distribution")
    r.table(
        ["Change from the exact mixture", "Mean", "Lower 2.5%", "Upper 97.5%"],
        [
            [label, *[num(exact["all", metric][k], 5) for k in ("mean", "lo", "hi")]]
            for label, metric in (
                ("Product of posterior marginals", "product_gap"),
                ("64 samples from the product", "product64_gap"),
                ("Single median probability model", "median_gap"),
            )
        ],
        [216, 83, 95, 96],
        dy=18,
        size=8.05,
        accent=(1,),
    )
    r.note(
        f"Percentile limits use 2,000 bootstrap draws of {count(total)} tasks. Each draw keeps all 32 query rows and the exact and approximate predictions for a task together."
    )
    r.box(
        "Interpretation",
        "This diagnostic uses the order of changes above. It isolates the sources of a score difference on fixed data. The paper did not report these intermediate estimates. The primary GP score is calculated directly from the raw predictions.",
    )


def interrupted_model(r):
    rows = read(PROOF / "interim.csv")
    checks = read(PROOF / "interim_recheck.csv")
    assert all(z["full_schedule"] == "False" and z["step"] == "36662" for z in rows)
    cells = {(z["study"], z["design"], z["metric"]): z for z in rows}
    groups = [
        ("main", "Main", 1),
        ("low", "Low dimension", 3),
        ("known", "Known truth", 12),
        ("sweep", "Interaction", 6),
    ]
    r.start(
        "33   /   Main model   /   Intermediate checkpoint",
        "Performance after 36,662 updates",
        "The main training run had processed 5,812,638 simulated tasks at this checkpoint. We evaluated its saved parameters on Apple Metal with BF16 arithmetic. The protocol calls for 80,000 updates. These results are excluded from the primary comparisons.",
    )
    r.heading("Average precision across datasets")
    body = []
    for key, title, number in groups:
        z = cells.get((key, "all", "auprc"))
        if not z:
            continue
        body.append(
            [
                title,
                f"{count(z['cases'])} / {count(z['planned'])}",
                num(z["estimate"], 4),
                num(z["lo"], 4),
                num(z["hi"], 4),
                r.value(number, "main-0", "auprc", reference=True),
            ]
        )
    r.table(
        ["Study", "Datasets", "AP", "Lower", "Upper", "Paper"],
        body,
        [111, 101, 72, 72, 72, 62],
        dy=20,
        size=8.0,
        accent=(2,),
    )
    r.note(
        "The limits are the 2.5th and 97.5th percentiles of 2,000 bootstrap means from the available datasets. They condition on this checkpoint. A partial grid may overrepresent some settings. Paper gives the published main-model value at the end of training."
    )
    r.heading("Ranking and selection by signal design")
    body = []
    for key, title, _ in groups[:3]:
        for d in ("A", "B", "C", "D"):
            a = cells.get((key, d, "auprc"))
            if a:
                body.append(
                    [
                        title + "   /   " + d,
                        count(a["cases"]),
                        *[
                            num(cells[key, d, m]["estimate"])
                            for m in ("auprc", "tpr", "fdp", "exact", "selected")
                        ],
                    ]
                )
    r.table(
        ["Study / design", "Cases", "AP", "TPR", "FDP", "Exact", "Size"],
        body,
        [132, 55, 62, 61, 63, 59, 58],
        dy=16,
        size=7.65,
        accent=(2, 5),
    )
    r.note(
        "Each dataset contributes equally. The last four columns use the original strict 0.5 threshold. Exact is the proportion recovering the entire active set. Size is the average number of selected variables."
    )
    changed = sum(int(z["changed_scores"]) for z in checks)
    flipped = sum(int(z["changed_decisions"]) for z in checks)
    variables = sum(int(z["variables"]) for z in checks)
    r.box(
        "Second evaluation of the same weights",
        f"We compared the first replicate of the main and low-dimensional grids against the earlier BF16 precision check. Across {count(len(checks))} identical datasets and {count(variables)} probabilities, {count(changed)} values and {count(flipped)} selection decisions changed. This checks repeatability of inference with a fixed model.",
    )


def early_prediction(r):
    source = load(PROOF / "prediction_pairs.json")
    rows = read(PROOF / "prediction_groups.csv")
    overall = source["overall"]
    assert source["settings"] == 144 and source["step"] == 36662
    assert source["repeats"] == 1 and source["required_repeats"] == 50
    r.start(
        "34   /   Main model   /   Intermediate checkpoint",
        "Prediction on held-out observations",
        "We compared the 36,662-step model with the eight-member TabPFN ensemble on the first replicate of all 144 simulation settings. The paper uses 50 replicates per setting and finishes training the main model. This panel is an early check.",
    )
    r.heading("Root mean squared error relative to TabPFN")
    body = []
    names = {
        "design": "Design",
        "p": "Predictors",
        "n": "Rows",
        "rho": "Correlation",
        "snr": "Signal / noise",
    }
    for row in rows:
        if row["field"] == "all":
            title = "All settings"
        else:
            title = names[row["field"]] + "   " + row["group"]
        body.append(
            [
                title,
                count(row["settings"]),
                num(row["bma_tab"]),
                num(row["oracle_tab_s0"]),
                num(row["mpm_oracle"]),
                count(row["smaller"]),
                count(row["above_105"]),
            ]
        )
    r.table(
        ["Settings", "Count", "BMA", "Oracle", "MPM / true", "Better", "Above 1.05"],
        body,
        [127, 48, 52, 64, 69, 58, 72],
        dy=16,
        size=7.85,
        accent=(2,),
    )
    r.note(
        "Ratios are geometric means across settings. BMA compares the average over 64 subset draws with TabPFN on all variables. Oracle gives both methods the true variables. MPM / true compares SelectPFN's thresholded subset with its own oracle. Better counts BMA ratios below one. Each block groups the same settings."
    )
    r.heading("Reading the ratios")
    r.para(
        f"The overall BMA ratio was {num(overall['bma_tab'])}. Table 9 gives {r.value(9, 'main-0', 'bma_tab', reference=True)} for the finished model. In the early panel, {count(overall['above_105'])} settings had a ratio above 1.05 and the largest was {num(overall['largest'])}. With one replicate, an individual test set has more influence on these extremes."
    )
    r.para(
        f"The continuous ranked probability score averaged {num(overall['crps'])}. Each set of 64 draws contained {num(overall['unique'], 1)} distinct subsets on average. Repeated draws use the same predicted distribution and retain their multiplicity in the average."
    )
    r.box(
        "Data and subset checks",
        f"We regenerated {count(source['held_out_rows'])} held-out observations and compared training and test fingerprints for both methods. All {count(source['verified_pips'])} inclusion probabilities agreed with the selection run. Replaying the {count(source['draws'])} subset draws reproduced every distinct-subset count.",
    )


def design_d_draws(r):
    src = PROOF / "response_draws"
    audit = load(src / "checks.json")
    samples = read(src / "by_seed.csv")
    stats = {(s["study"], s["metric"]): s for s in read(src / "variation.csv")}
    assert audit["step"] == 36662 and audit["fits"] == 8060 and len(samples) == 195
    assert audit["changed_on_same_draw"] == 0 and audit["max_standardized_noise_difference"] <= 1e-12
    groups = [("main", "Main"), ("low", "Low dimension"), ("known", "Known truth")]
    r.start(
        "35   /   Intermediate checkpoint   /   Sensitivity",
        "The missing weights in design D",
        "Design D uses a fixed neural network to generate the response. Its weights were omitted from the paper. We held SelectPFN at step 36,662 and changed only the response network. Each draw was held fixed across datasets.",
    )
    r.heading("Average precision across fixed networks")
    r.rect(M, r.y - 1, 14, 4, TEAL)
    r.text(M + 20, r.y - 2, "64 alternative draws", 8.65)
    r.rect(M + 158, r.y - 2, 6, 6, RUST)
    r.text(M + 170, r.y - 2, "Original draw in this reproduction", 8.65)
    r.y -= 22
    x0, span = M + 100, WIDTH - 115

    def x(v):
        return x0 + float(v) * span

    for j in range(6):
        r.text(x(j / 5), r.y, f"{j / 5:.1f}", 8, "Body", MUTED, "center")
        r.rect(x(j / 5) - 0.35, r.y - 94, 0.7, 88, LINE)
    for key, title in groups:
        r.y -= 27
        r.text(M, r.y - 2, title, 8.35, "Bold", TEXT)
        r.rule(r.y, x(0), span, LINE)
        values = [z for z in samples if z["study"] == key]
        assert sorted(int(z["seed"]) for z in values) == list(range(65))
        for z in values:
            i = int(z["seed"])
            if i:
                r.ink(TEAL)
                r.c.circle(x(z["auprc"]), r.y + ((i * 17) % 9 - 4) * 1.65, 1.38, stroke=0, fill=1)
        center = x(stats[key, "auprc"]["original"])
        r.rect(center - 4.5, r.y - 4.5, 9, 9, WHITE)
        r.rect(center - 3.15, r.y - 3.15, 6.3, 6.3, RUST)
    r.y -= 27
    r.note(
        "Each point averages two replicates of every setting for the specified study. Vertical offsets separate nearby points. The same 65 draws were used in the least-squares diagnostic. No draw was chosen for its agreement with the paper."
    )
    r.heading("Variation across response networks")
    body = []
    for key, title in groups:
        for metric, label in (("auprc", "AP"), ("tpr", "TPR"), ("fdp", "FDP")):
            z = stats[key, metric]
            body.append(
                [title + "   /   " + label, count(z["cases"])]
                + [num(z[k]) for k in ("original", "average", "sd", "p05", "p95")]
            )
    r.table(
        ["Grid / metric", "Cases", "Original", "Mean", "SD", "5th pct.", "95th pct."],
        body,
        [135, 49, 64, 57, 51, 65, 69],
        dy=16,
        size=7.7,
        accent=(2, 3),
    )
    r.note(
        "The mean, standard deviation and percentiles describe the alternative networks. They measure sensitivity to a single shared draw. AP is average precision, TPR is the true positive rate and FDP is the false discovery proportion."
    )
    full = {
        z["design"]: float(z["estimate"])
        for z in read(PROOF / "interim.csv")
        if z["study"] == "main" and z["metric"] == "auprc" and z["complete_grid"] == "True"
    }
    figure = {
        z["x"]: float(z["y"])
        for z in read(REF / "markers.csv")
        if z["figure"] == "1" and z["series"] == "main-0"
    }
    abc = 25 * sum(full[d] - figure[d] for d in "ABC")
    d = 25 * (full["D"] - figure["D"])
    main = stats["main", "auprc"]
    delta = 25 * (float(main["original"]) - float(main["average"]))
    higher = sum(z["study"] == "main" and float(z["auprc"]) > float(main["original"]) for z in samples)
    r.para(
        f"Only {higher} of the 64 alternatives scored above the original draw in the main study. Averaged over the 72 paired cases, the change has a magnitude of {delta:.2f} percentage points after applying design D's one-quarter weight. This is a sensitivity estimate from two replicates per setting."
    )
    r.box(
        "Contribution to the main-grid discrepancy",
        f"Across the original 7,200 cases, design D contributes {d:+.2f} percentage points to the difference from Figure 1. Designs A through C together contribute {abc:+.2f}. This arithmetic locates a discrepancy. The paper's training history and response network remain unknown.",
    )
    r.note(
        f"All {count(audit['same_draw_probability_checks'])} inclusion probabilities for the original draw matched the earlier run. All draws shared the same covariates, active features and standardized observation noise. The noise scale was adjusted to preserve each requested signal-to-noise ratio."
    )


def early_calibration(r):
    audit = load(PROOF / "intermediate_calibration.json")
    stats = audit["summary"]
    strata = read(PROOF / "intermediate_calibration_strata.csv")
    bins = read(PROOF / "intermediate_calibration_bins.csv")
    assert audit["tasks"] == 10000 and audit["step"] == 36662
    assert len(strata) == 10 and stats["observable"] == 10
    r.start(
        "36   /   Intermediate checkpoint   /   Calibration",
        "Are the probabilities calibrated?",
        f"The 36,662-step model assigned inclusion probabilities to {count(stats['pairs'])} variables across 10,000 held-out tasks. The simulator identified {count(stats['positives'])} active variables. The checks below use the same number of tasks as Table 8 and an earlier training checkpoint.",
    )
    r.heading("Calibration across all variables")
    r.table(
        ["Source", "Expected error", "Largest gap", "Average precision", "Within 0.05"],
        [
            [
                "Intermediate",
                num(stats["ece"], 5),
                num(stats["deviation"], 5),
                num(stats["auprc"], 4),
                f"{stats['within']} / 10",
            ],
            [
                "Table 8",
                *[r.value(8, "main-0", m, reference=True) for m in ("ece", "deviation", "auprc")],
                r.value(8, "main-0", "within", reference=True) + " / 10",
            ],
        ],
        [107, 99, 88, 110, 86],
        dy=21,
        size=8,
        accent=(1, 2),
    )
    r.note(
        "For each of ten equal-sized groups ordered by predicted probability, we compare the mean probability with the fraction of variables that are active. Expected error is the size-weighted mean absolute difference. Largest gap is the maximum absolute difference."
    )
    r.heading("Where calibration changes")
    titles = {
        "dependence=indep": "Independent",
        "dependence=factor": "Latent factors",
        "dependence=block": "Block correlation",
        "dependence=ar1": "AR(1)",
        "n=<100": "Rows below 100",
        "n=100-299": "Rows 100 to 299",
        "n=>=300": "Rows 300 or more",
        "p=5-20": "Variables 5 to 20",
        "p=21-100": "Variables 21 to 100",
        "p=101-500": "Variables 101 to 500",
    }
    by = {z["group"]: z for z in strata}
    body = []
    for k, title in titles.items():
        z = by[k]
        body.append(
            [
                title,
                count(z["tasks"]),
                count(z["pairs"]),
                num(z["ece"], 4),
                num(z["deviation"], 4),
                r.value(17, k, "main-0", reference=True),
            ]
        )
    r.table(
        ["Observable group", "Tasks", "Variables", "Exp. error", "Largest gap", "Table 17"],
        body,
        [133, 64, 78, 73, 78, 64],
        dy=16,
        size=7.85,
        accent=(4,),
    )
    r.note(
        "Each task belongs to one group for dependence, one for row count and one for variable count. The final column is the published largest gap. Groups defined by the true signal or support appear separately in the comparison file."
    )
    r.heading("How much does binning matter?")
    variants = {int(z["bins"]): z for z in bins if z["order"] == "report"}
    r.table(
        ["Equal-mass bins", "Expected error", "Largest gap", "Tied boundaries"],
        [
            [
                str(n),
                num(variants[n]["ece"], 6),
                num(variants[n]["deviation"], 5),
                f"{variants[n]['boundaries_in_ties']} / {n - 1}",
            ]
            for n in (5, 10, 20, 50)
        ],
        [115, 129, 115, 131],
        dy=16,
        size=7.9,
        accent=(2,),
    )
    largest = max(strata, key=lambda z: float(z["max_over_ties"]))
    gap = float(largest["max_over_ties"])
    r.para(
        f"With ten bins, {stats['robust_groups']} of the ten groups stay within 0.05 for every ordering of equal scores. The largest possible gap is {num(gap, 5)} in the group labelled “{titles[largest['group']]}”. This check holds the probabilities and active variables fixed."
    )
    if "only_sensitive_bin" in stats:
        tied = stats["only_sensitive_bin"]
        r.note(
            f"Only bin {tied['bin']} in that group can cross the threshold. Uniformly shuffling equal scores gives a {100 * tied['random_exceedance']:.2f}% chance of crossing it. This calculation conditions on the measured scores."
        )


def early_response(r):
    evidence = load(PROOF / "intermediate_response.json")
    total = evidence["summary"]
    groups = {d["group"]: d for d in read(PROOF / "intermediate_response_groups.csv")}
    assert total["datasets"] == 350 and evidence["step"] == 36662
    r.start(
        "37   /   Intermediate checkpoint   /   Real responses",
        "What does sparse selection cost?",
        f"We rechecked {count(evidence['permuted_columns'])} permuted columns and {count(evidence['draws'])} subset draws at step 36,662. We kept all 350 cases, including {count(total['no_selection'])} in which no variable exceeded an inclusion probability of 0.5.",
    )
    r.heading("Comparison with Table 13")
    metrics = ("selected", "nulls", "null_share", "tab_ratio")
    r.table(
        ["Source", "Selected", "Permuted", "Null share", "RMSE / TabPFN"],
        [
            ["Intermediate", *[num(total[k], 4) for k in metrics]],
            ["Table 13", *[r.value(13, "main-0", k, reference=True) for k in metrics]],
        ],
        [110, 84, 84, 85, 127],
        dy=21,
        size=8.2,
        accent=(3, 4),
    )
    r.note(
        f"Only the appended columns are known nulls. They account for {total['total_nulls']} of {total['total_selected']} selections. The table averages each case’s null share, counting an empty choice as zero. Pooling the selections would instead give {total['pooled_share']:.4f}."
    )
    r.heading("Two prediction rules on the same held-out rows")
    names = [
        ("Superconductivity", "superconduct"),
        ("US crime", "us_crime"),
        ("Tecator", "tecator"),
        ("Topo 2.1", "topo_2_1"),
        ("All sources", "all"),
    ]
    rows = []
    for title, k in names:
        v = groups[k]
        rows.append(
            [
                title,
                v["datasets"],
                num(v["selected"], 2),
                v["total_nulls"],
                v["no_selection"],
                num(v["tab_ratio"]),
                num(v["mpm_ratio"]),
            ]
        )
    r.table(
        ["Source", "Cases", "Avg. size", "Nulls", "Empty", "BMA", "MPM"],
        rows,
        [125, 58, 68, 54, 56, 64, 65],
        dy=18,
        size=8,
        accent=(5,),
    )
    r.note(
        "Nulls counts all selected permuted columns. Empty counts cases with no selected variable. BMA averages predictions over 64 sampled subsets. MPM uses the variables with probabilities above 0.5. Both columns show geometric mean RMSE ratios to the eight-estimator TabPFN fit on every column."
    )
    r.heading("Where the gap arises")
    r.para(
        f"Model averaging reduced RMSE relative to the single selected model in {total['averaged_better']} of 350 cases. It beat TabPFN in {total['bma_better']}. Tecator accounts for {evidence['tecator_log_fraction']:.1%} of the total log ratio. Omitting just those 50 cases in a sensitivity check reduces the combined ratio from {total['tab_ratio']:.3f} to {evidence['tecator_excluded_ratio']:.3f}."
    )
    r.heading("Uncertainty across datasets")
    intervals = []
    for key, name in (
        ("null_share", "Null share"),
        ("tab_ratio", "BMA / TabPFN"),
        ("mpm_ratio", "MPM / TabPFN"),
        ("bma_mpm", "BMA / MPM"),
    ):
        row = evidence["intervals"][key]
        intervals.append([name, *[num(row[k], 4) for k in ("estimate", "lo", "hi")]])
    r.table(
        ["Statistic", "Estimate", "Lower 95% limit", "Upper 95% limit"],
        intervals,
        [154, 92, 122, 122],
        dy=17,
        size=8,
        accent=(1,),
    )
    r.note(
        "Each of 2,000 bootstrap resamples keeps the predictions together within a dataset. The last two rows are additional comparisons. The intervals condition on the fitted models."
    )
    verified = evidence["reference_test_matches"]
    repeated = evidence.get("reference_retested", 0)
    detail = (
        f" We reran {repeated} earlier cases. The largest absolute change in reference RMSE was {evidence['max_absolute_difference']:.3g}."
        if repeated
        else " The other reference records predate the test fingerprints."
    )
    r.box(
        "Which data were verified?",
        f"We matched all 350 training splits and regenerated {count(total['held_out'])} test rows. Their fingerprints agree with all 350 model records and {verified} original TabPFN records."
        + detail,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("output/report"))
    args = parser.parse_args()
    fonts()
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    temp = WORK / "SelectPFN-independent.pdf"
    doc = Report(args.source, temp)
    pages = [
        overview,
        training,
        paper_training,
        selection,
        low_and_real,
        support,
        interactions,
        seeds,
        gp,
        calibration,
        knockoffs,
        toy,
        coverage,
        provenance,
        identities,
        host_replication,
        prior_frequencies,
        spectral_precision,
        posterior_reliability,
        gp_control_differences,
        control_settings,
        low_attribution,
        bart_bootstrap,
        precision_panel,
        redraw_checks,
    ]
    panels = PROOF / "panels"
    if (panels / "sensitivity_status.csv").is_file():
        present = {item["panel"] for item in read(panels / "sensitivity_status.csv")}
        if "ard_path" in present:
            pages.append(likelihood_path)
        if "gp_dart_sizes" in present:
            pages.append(tree_panel)
        if {"neural_low", "neural_main"} <= present:
            pages.append(neural_panel)
        if "design_c_moments" in present:
            pages.append(c_moments)
    if (PROOF.parent / "short" / "omega_diagnostic.csv").is_file():
        pages.append(reduced_omega)
    if (args.source / "response_components.csv").is_file():
        pages.append(costs_by_source)
    short = PROOF.parent / "short" / "coverage.csv"
    if short.exists() and {"gp-25k", "gp-100k"} <= {
        z["method"] for z in read(short) if z["study"] == "gp" and z["records"] == "2000"
    }:
        pages.append(shortened_gp)
    if (panels / "gp_mixtures.csv").exists() and (panels / "mixture_short_25k.csv").exists():
        pages.append(posterior_mixtures)
    manifest = PROOF / "record_manifest.json"
    if manifest.exists() and any(
        s["report"] == "output/interim" for s in load(manifest).get("secondary", [])
    ):
        pages.append(interrupted_model)
        paired = PROOF / "prediction_pairs.json"
        if paired.exists() and any(
            z["study"] == "prediction" and z["method"] == "main-0" and int(z["records"]) >= 144
            for z in read(PROOF.parent / "interim" / "jobs.csv")
        ):
            pages.append(early_prediction)
        jobs = read(PROOF.parent / "interim" / "jobs.csv")
        if (PROOF / "response_draws" / "checks.json").is_file() and any(
            z["study"] == "main" and z["method"] == "main-0" and z["records"] == "7200" for z in jobs
        ):
            pages.append(design_d_draws)
        if (PROOF / "intermediate_calibration.json").is_file() and any(
            z["study"] == "calibration" and z["method"] == "main-0" and z["records"] == "10000"
            for z in jobs
        ):
            pages.append(early_calibration)
        if (PROOF / "intermediate_response.json").is_file() and any(
            z["study"] == "response" and z["method"] == "main-0" and z["records"] == "350" for z in jobs
        ):
            pages.append(early_response)
    if manifest.exists() and any(
        s["report"] == "output/budget/report" for s in load(manifest).get("secondary", [])
    ):
        from scripts.budget_pages import add_pages

        add_pages(pages)
    for page in pages:
        page(doc)
    doc.save()
    checks = []
    with fitz.open(temp) as pdf:
        assert len(pdf) == len(pages)
        for n, page in enumerate(pdf, 1):
            words = page.get_text("words")
            assert words and "Independent reproduction" in page.get_text()
            assert all(
                -0.2 <= x0 < x1 <= W + 0.2 and -0.2 <= y0 < y1 <= H + 0.2 for x0, y0, x1, y1, *_ in words
            )
            assert "\ufffd" not in page.get_text()
            checks.append(dict(page=n, words=len(words), bottom_pt=doc.bottoms[n - 1]))
    (PROOF / "independent_pdf.json").write_text(json.dumps(checks, indent=2) + "\n")
    temp.replace(OUT / temp.name)


if __name__ == "__main__":
    main()
