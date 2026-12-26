"""Print the public paper and the fixed balanced panel side by side.

Only read already computed records. Source cells are independently keyed to
the public target ledger. A missing measurement cannot inherit a paper value.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pymupdf as fitz
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from scripts.extract_targets import FIELDS, PAGES, row_name, split_value
from scripts.research_report import (
    INK,
    LINE,
    MUTED,
    PALE,
    RUST,
    TEAL,
    TEXT,
    WHITE,
    fonts,
    load,
    pretty,
    read,
    sw,
)
from selectpfn.report import dump

W, H = landscape(A4)
LEFT = 32
BODY = W - 2 * LEFT
MISSING = "…"
NA = "–"
FILE = "SelectPFN-comparison.pdf"
PUBLIC = "https://arxiv.org/abs/2610.21950v1"

# Heading, row column, numeric column labels, relative widths, reading notes.
DESIGN = {
    1: (
        "Variable selection on the main grid",
        "Method",
        "Cases|AUPRC|AUROC|True positive rate|False discovery|Exact support",
        [137, 47, 117, 117, 117, 117, 117],
        "Average precision and ROC area measure ranking. The last three columns use the model’s selected set. For SelectPFN a variable enters when its inclusion probability exceeds 0.5.",
        "The adapted sample has five replicates per setting. TabPFN permutation uses one replicate per setting and one estimator. The paper used ten replicates for that comparison.",
    ),
    2: (
        "How the large model compares",
        "First model minus second",
        "Paired cases|Difference in AUPRC|Wilcoxon p|Holm p",
        [254, 94, 171, 119, 124],
        "These contrasts use the same datasets for both methods. Positive differences favour SelectPFN-L. The paired test ignores zero differences.",
        "This table repeats the large-model rows of Table 15. Its adjusted p-values use all 27 hypotheses. We require the whole family before calculating them.",
    ),
    3: (
        "Selection with 20 predictors",
        "Method",
        "Cases|AUPRC|True positive rate|False discovery|A|B|C|D",
        [131, 47, 118, 118, 118, 55, 55, 55, 55],
        "A through D are average precision by design. The aggregate score pools all four. TabPFN uses SHAP scores for this study.",
        "The fixed grid has 48 settings. We use five datasets per setting for selection and one for SHAP. SHAP uses eight estimators, 20 background rows and 30 explained rows.",
    ),
    4: (
        "Recovering the exact set of active predictors",
        "Design and rows",
        "Main · exact|Main · FNR|Large · exact|Large · FNR",
        [188, 147, 147, 147, 147],
        "Exact recovery requires every active predictor and no inactive ones. The false negative rate (FNR) is the fraction of true predictors the method misses.",
        "This subset of Table 18 averages over predictor count, correlation and signal strength. Each displayed cell has 90 adapted datasets when complete, compared with 540 in the paper.",
    ),
    5: (
        "Removing the interaction-only family",
        "Prior",
        "AUPRC|C · AUPRC|C · p = 20|C · detect pair|C · exact",
        [164, 157, 106, 106, 116, 106],
        "Both models have width 128. The ablation also removes the weak-effect regime and restores main effects to the pairwise family. Its six remaining family weights change together.",
        "C denotes design C. The last two columns use 800 rows. Pair detection averages the two inclusion indicators for the variables that enter only through their interaction.",
    ),
    6: (
        "Prior weight and the detection threshold",
        "Model or prior mass",
        "t50 · x3, x4|t50 · x1, x2|Detect · 800|Detect · 1,000|AUPRC",
        [195, 130, 130, 100, 108, 79],
        "The fitted t50 is the information index at 50% detection. The two detection columns use signal-to-noise ratios of 5 and 20 respectively. Each adapted model sees 20 tests per setting.",
        "“Not reached” means the fitted threshold exceeds the tested range. A leading < marks a threshold below the grid. Neither limit has a finite interval here. The last five models are reference fits.",
    ),
    7: (
        "Amortized inference against an exact GP posterior",
        "Model and adapted steps",
        "Mean absolute error|Set agreement|No near ties|Random errors|NLL gap",
        [179, 130, 128, 128, 128, 82],
        "We compare the network probability q with the exact inclusion probability π. Set agreement requires identical sets above 0.5. The no-near-ties analysis excludes tasks with any exact probability less than 0.1 away from 0.5.",
        "The control randomizes error signs and assignments within each task. Lower predictive negative log-likelihood (NLL) gaps are better. The small network’s two stages correspond to 25,000 and 100,000 original updates. The large network corresponds to 80,000.",
    ),
    8: (
        "Calibration of inclusion probabilities",
        "Network",
        "ECE|Largest deviation|AUPRC|Strata within ±0.05",
        [158, 115, 169, 131, 187],
        "Expected calibration error (ECE) averages absolute differences between predicted and observed inclusion frequencies across ten equal-mass bins. The second column gives the largest difference.",
        "The adapted panel pools predictors from 1,000 held-out tasks. The last column counts observable groups meeting the 0.05 criterion. Table 17 lists the deviations for each group.",
    ),
    9: (
        "Prediction against TabPFN on all columns",
        "Model",
        "BMA / TabPFN|Above 1.05|Worst ratio|MPM / oracle|Oracle ratio|BMA CRPS",
        [133, 149, 94, 89, 111, 101, 97],
        "The first ratio compares 64-draw Bayesian model averaging (BMA) with TabPFN. Values below one favour BMA. The geometric mean uses all 144 settings with one test dataset per setting in the adapted run.",
        "MPM uses estimated inclusion probabilities above 0.5. Both oracles see the true active set. The oracle ratio compares SelectPFN with TabPFN on that set. Lower continuous ranked probability scores (CRPS) are better.",
    ),
    10: (
        "False discoveries and power with knockoffs",
        "Support / construction / statistic",
        "FDR at 0.1|Power at 0.1|FDR at 0.2|Power at 0.2|Cases",
        [249, 123, 102, 123, 102, 70],
        "Small denotes designs A–D with at most eight active variables. Dense denotes L20 and B20, each with 20. The exact construction uses known Gaussian covariance. Second order uses estimated covariance.",
        "Rates are averaged across datasets. Parentheses give standard errors. The two nominal levels reuse each score vector, and both constructions use the same simulated dataset.",
    ),
    11: (
        "Sensitivity to the training seed",
        "Initialization",
        "AUPRC|Exact support|C · AUPRC|ECE|C · exact at 800",
        [151, 124, 128, 119, 111, 140],
        "The same 720 main datasets are scored under three independently trained networks. Repeated predictions on one dataset count as one experimental unit in the paired uncertainty analysis.",
        "The final row gives the mean and sample standard deviation across three training seeds. ECE uses 1,000 held-out tasks. The last column averages 90 support cases for design C with 800 rows.",
    ),
    12: (
        "Known active sets on observed covariates",
        "Method",
        "Cases|AUPRC|Superconduct.|US crime|Tecator|Topo 2.1|False discovery",
        [128, 50, 135, 105, 82, 75, 80, 119],
        "The covariates come from four public OpenML matrices. Responses follow the same A–D designs as the synthetic benchmark, so the active sets are known. Columns for individual sources show AUPRC.",
        "The balanced panel uses 280 datasets across 56 settings. Methods share training rows and outcomes. Sources with two sample sizes receive twice the weight of Tecator.",
    ),
    13: (
        "Predicting observed responses with added nulls",
        "Method",
        "Cases|Selected|Nulls selected|Null share|RMSE / TabPFN",
        [164, 72, 102, 121, 145, 156],
        "Permuted copies of covariates serve as known nulls. A method that selects nothing contributes a null share of zero. A lower null share can accompany a smaller selected set.",
        "The adapted run has 70 train/test splits. The last column gives the geometric mean of paired prediction-error ratios. Values below one favour the method over TabPFN on every column.",
    ),
    15: (
        "All paired differences in average precision",
        "First model minus second",
        "Paired cases|Difference in AUPRC|Wilcoxon p|Holm p",
        [254, 94, 171, 119, 124],
        "Each pair uses the intersection of its two predeclared sets of tasks. Intervals resample whole differences. Holm correction covers the 27 comparisons on both pages together.",
        "A positive difference favours the first model. Ties are omitted from the signed-rank test. The permutation-importance comparison uses one split per setting. Other comparisons use five.",
    ),
    16: (
        "Ranking performance by simulation design",
        "Design",
        "Main|Large|DART|Lasso|HSIC-Lasso|Group-MCP|TabPFN perm.",
        [55, 102, 102, 102, 102, 102, 102, 108],
        "Each cell gives average precision and a 95% interval on one simulation design. A is a Friedman function, B is additive, C includes a pure interaction and D uses a fixed neural network.",
        "The paper does not identify the original neural weights for D. The new experiments retain one seeded draw for every method. A separate sensitivity study checks 64 additional draws.",
    ),
    17: (
        "Largest calibration error within each stratum",
        "Group",
        "Predictor pairs|Main|Large",
        [269, 177, 150, 150],
        "Each deviation is the largest absolute bin error after dividing predictor pairs into ten equally sized groups within a stratum. Strata can overlap, so their counts do not add up to the overall sample.",
        "The paper’s two final support labels overlap at ten. The new calculation assigns ten to the 4–10 group and uses eleven or more in the last group. The table retains the published labels.",
    ),
    18: (
        "Support recovery across all six designs",
        "Design and rows",
        "Main · exact|Main · FNR|Main · FPR|Large · exact|Large · FNR|Large · FPR",
        [129, 103, 103, 103, 111, 111, 111],
        "Exact recovery requires the whole set to be correct. FNR and FPR divide missed active variables and wrongly included inactive variables by the corresponding set sizes.",
        "Each complete adapted cell has 90 cases across 18 settings. Designs L and L10 are linear. Table 4 repeats selected rows from this grid.",
    ),
    19: (
        "Prediction error relative to the noise floor",
        "Design and rows",
        "Main · BMA|Main · oracle|Large · BMA|Large · oracle|OLS · oracle",
        [153, 114, 116, 119, 122, 119],
        "The geometric mean of test RMSE divided by the noise scale equals one at the noise floor. Each complete adapted cell uses the first replicate of all 18 settings for that design and row count.",
        "BMA averages 64 sampled subsets. The network oracles and ordinary least squares (OLS) receive the true active set. OLS still assumes a linear response.",
    ),
    20: (
        "Paired comparisons for 20 predictors",
        "First model minus second",
        "Paired cases|Difference in AUPRC|Wilcoxon p|Holm p",
        [254, 94, 171, 119, 124],
        "Positive differences favour the first network. Each Wilcoxon test uses matched average precision scores. The Holm family contains all eight comparisons on this page.",
        "The comparison with SHAP uses the first dataset in each of 48 settings, and the remaining methods use five per setting. Intervals resample pairs of scores.",
    ),
}
FIG_AT = {2: 1, 5: 2, 6: 3, 8: 4, 10: 5, 16: 6}
FIG_NOTES = {
    1: "Each cluster compares methods on the same design. Score differences can reflect training duration, simulation details and the number of test datasets. The paper’s markers were read from the vector artwork.",
    2: "Design C contains two active variables whose marginal signals can be weak. The comparison holds the model width fixed when changing the prior and keeps sample sizes separate.",
    3: "The interaction-only family receives five prior weights. Zero has one initialization. The other weights have two. The left plot pools observations with a common information index.",
    4: "The horizontal axis is the mean inclusion probability in a bin. A positive residual means more variables were active than the model predicted. The reference band extends 0.05 above and below zero.",
    5: "The two panels refer to the same large-support datasets. Read power together with the false discovery rate. The horizontal target lines identify the nominal error levels.",
    6: "The toy experiment enumerates all 304 candidate structures for each of 2,100 simulated datasets. The same data are evaluated at seven prior weights. The line is fitted without training a neural model.",
}


def checksum(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def render_value(record):
    if not record or not record["measured"]:
        return MISSING
    value = record["display"]
    if record["metric"] in ("p", "holm") and value[0] != "<":
        p = float(record["measured"])
        if p == 0:
            return "<1e-300"
        if p < 0.001:
            return f"{p:.2g}"
        return f"{p:.4g}"
    if record["metric"].startswith("t50_") and not value.startswith("<") and value != "not reached":
        return f"{float(record['measured']):,.0f}"
    if record["metric"] in ("pairs", "count") and record["statistic"] == "estimate":
        return f"{int(record['measured']):,}"
    return value


def combine(values):
    """Show only statistics that the original cell requested, never invent a bound."""
    if not values:
        return NA
    point = values["estimate"]
    if point == MISSING or point == "not reached" or (point.startswith("<") and "lo" in values):
        return point
    if "lo" in values:
        return f"{point} [{values['lo']}, {values['hi']}]"
    for name, template in (("se", "{} ({})"), ("sd", "{} ± {}"), ("denominator", "{}/{}")):
        if name in values:
            return template.format(point, values[name])
    return point


def label(i, key, row):
    if i in (2, 15, 20):
        return " − ".join(pretty(x) for x in key.split("-vs-"))
    if i in (4, 18, 19):
        return f"{row[0]}   ·   {int(row[1]):,}"
    if i == 5:
        return "Standard prior" if key == "main-0" else "Ablation"
    if i == 6 and key.startswith("omega-"):
        w, s = key.split("-")[1:]
        return f"ω = {int(w) / 100:.2f}    ·    seed {s}"
    if i == 7:
        return {
            "gp-25k": "Small, 1,250",
            "gp-100k": "Small, 5,000",
            "gp-large": "Large, 4,000",
            "gpard": "GP-ARD",
        }.get(key, pretty(key))
    if i == 10:
        g, k, m = key.split("-")
        return "  /  ".join(
            ["Small" if g == "small" else "Dense", "exact" if k == "exact" else "second order", pretty(m)]
        )
    if i == 11:
        return "Mean ± SD" if key == "mean" else f"Seed {key[-1]}"
    if i == 17:
        return (
            key.replace("=>=", " ≥ ")
            .replace("=<", " < ")
            .replace(">=", " ≥ ")
            .replace("=", " = ")
            .replace("dependence", "Dependence")
            .replace("family", "Family")
            .replace("ar1", "AR(1)")
            .replace("indep", "independent")
            .replace(" = gp", " = GP")
            .replace(" = mlp", " = MLP")
        )
    return pretty(key)


def keyed_tables(report, reference=Path("reference")):
    """Join the two independently generated files by full key and verify every original cell."""
    ledger = read(report / "comparison.csv")
    targets = read(reference / "targets.csv")
    if len(ledger) != 1465 or len(targets) != len(ledger):
        raise ValueError("Expect 1,465 original entries")

    def identity(v):
        return int(v["table"]), v["row"], v["metric"], v["statistic"]

    keyed = {identity(r): r for r in ledger}
    if len(keyed) != len(ledger) or any(
        any(keyed[identity(r)][k] != v for k, v in r.items()) for r in targets
    ):
        raise ValueError("Published target changed or duplicated")
    result = {}
    for table in load(reference / "tables.json"):
        i = table["table"]
        if i == 14:
            continue
        fields = FIELDS[i].split()
        names = DESIGN[i][2].split("|")
        if len(fields) != len(names) or len(fields) + 1 != len(DESIGN[i][3]):
            raise ValueError(f"Unexpected format for Table {i}")
        rows = []
        for index, x in enumerate(table["rows"]):
            k = row_name(i, index, x)
            cells = []
            for f, raw in zip(fields, x[-len(fields) :], strict=True):
                original = split_value(raw)
                actual = {}
                for stat, v in original.items():
                    r = keyed.pop((i, k, f, stat))
                    if r["published"] != v:
                        raise ValueError(f"Paper cell changed in Table {i} at {k}/{f}")
                    actual[stat] = render_value(r)
                if "estimate" in original and f in ("count", "pairs"):
                    original["estimate"] = f"{int(original['estimate']):,}"
                cells.append((combine(actual), combine(original)))
            rows.append((label(i, k, x), cells))
        result[i] = rows
    if keyed or set(result) != set(DESIGN):
        raise ValueError("Unexpected table or unmapped original values")
    return result


class Document:
    def __init__(self, folder, path):
        self.folder = folder
        self.c = canvas.Canvas(str(path), pagesize=(W, H), invariant=1, pageCompression=1)
        self.c.setTitle("SelectPFN | Tables and figures under a reduced compute budget")
        self.c.setAuthor("Independent reproduction study")
        self.c.setSubject("Public evidence and independent experiments for arXiv 2610.21950v1")
        self.rows = keyed_tables(folder)
        self.keys = read(folder / "comparison.csv")
        self.summary = load(folder / "panel_summary.json")
        self.panels = read(folder / "panel_coverage.csv")
        self.sections = read(folder / "adapted_coverage.csv")
        self.pages = []
        self.smallest = 100
        self.expected = []
        self.figures = []
        self.anchors = set()

    def block(self, x, y, w, h, fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def text(self, x, y, s, size=10, font="Body", color=TEXT, align="left", width=None):
        s = str(s)
        if width is not None and sw(s, font, size) > width:
            size = min(size, width / sw(s, font, 1))
        if size < 6.75:
            raise ValueError((len(self.pages), s, size, width))
        self.smallest = min(size, self.smallest)
        a = x - (
            0 if align == "left" else (sw(s, font, size) if align == "right" else sw(s, font, size) / 2)
        )
        if a < LEFT - 1 or a + sw(s, font, size) > W - LEFT + 1 or y > H - 10:
            raise ValueError((len(self.pages), s, x, y, a, size))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(a, H - y, s)
        return size

    def paragraph(self, x, y, w, s, size=10, dy=14, color=TEXT, font="Body"):
        lines = simpleSplit(s, font, size, w)
        for line in lines:
            self.text(x, y, line, size, font, color, width=w)
            y += dy
        return y

    def start(self, key, tag, title, ref=None):
        if self.pages:
            self.c.showPage()
        self.pages.append({"page": len(self.pages) + 1, "key": key, "label": title})
        if key in self.anchors:
            raise ValueError(key)
        self.anchors.add(key)
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title, key, 0, False)
        self.block(LEFT, 22, 20, 3, TEAL)
        self.text(LEFT + 29, 27, "SELECTPFN     /     INDEPENDENT EXPERIMENTS", 8.5, "Bold", TEAL)
        self.text(W - LEFT, 27, tag.upper(), 8.5, "Bold", MUTED, "right")
        self.block(LEFT, H - 40, BODY, 0.65, LINE)
        self.text(
            LEFT,
            H - 22,
            "Bin Luo   /   arXiv 2610.21950v1" + (f"   /   source page {ref}" if ref else ""),
            8.2,
            "Body",
            MUTED,
        )
        self.c.linkURL(
            PUBLIC + (f"#page={ref}" if ref else ""), (LEFT, 15, LEFT + 205, 35), relative=0, thickness=0
        )
        if len(self.pages) > 1:
            self.text(W - LEFT - 48, H - 22, "Contents", 8.5, "Bold", TEAL, "right")
            self.c.linkRect(
                "Contents", "contents", (W - LEFT - 103, 14, W - LEFT - 40, 35), relative=0, thickness=0
            )
        self.text(W - LEFT, H - 22, f"{len(self.pages):02d}", 9, "Bold", INK, "right")

    def headline(self, title, tagline):
        self.text(LEFT, 66, title, 23, "BookB", INK, width=BODY)
        if self.paragraph(LEFT, 89, BODY, tagline, 10.2, 14, MUTED) > 120:
            raise ValueError(title)

    def section(self, kind, i):
        return next(x for x in self.sections if x["section"] == kind and x["number"] == str(i))

    def contents(self):
        self.start("contents", "Reduced training schedule", "SelectPFN  /  Reproduction guide")
        self.text(LEFT, 76, "SelectPFN", 36, "BookB", INK)
        self.text(LEFT, 105, "Experimental results under a reduced compute budget", 17.5, "Body", INK)
        self.text(
            LEFT,
            131,
            "Independent measurements beside each published value, with matched comparisons and six redrawn figures.",
            10.9,
            "Body",
            MUTED,
        )
        m, b = self.summary["model"], self.summary["control"]
        pts = [v for v in self.keys if v["kind"] == "performance" and v["statistic"] == "estimate"]
        n = sum(bool(v["measured"]) for v in pts)
        if len(pts) != 848:
            raise ValueError("Unexpected estimate count")
        numbers = [
            (f"{n} / {len(pts)}", "Table estimates available"),
            (f"{m['complete']} / {m['jobs']}", "Model evaluations finished"),
            (f"{b['complete']} / {b['jobs']}", "Comparison groups finished"),
            ("116,168", "Shared numerical records"),
        ]
        self.block(LEFT, 152, BODY, 64, PALE)
        for j, (v, t) in enumerate(numbers):
            x = LEFT + BODY * j / 4 + 14
            self.text(x, 181, v, 17, "Bold", TEAL)
            self.text(x, 201, t, 9, "Body", TEXT)
        self.text(LEFT, 245, "Read the results", 14, "BookB", INK)
        for index in range(20):
            i = index + 1
            x = LEFT + (index // 10) * 267
            y = 270 + (index % 10) * 21
            self.nav(x, y, "t" + str(i), f"{i:02d}", SHORT[i], 242)
        x = LEFT + 534
        for index, name in enumerate(
            [
                "Ranking by design",
                "Pure interactions",
                "Prior weights",
                "Calibration",
                "Knockoff power and error",
                "Exact posterior thresholds",
            ],
            1,
        ):
            self.nav(x, 249 + index * 21, "f" + str(index), f"F{index}", name, 241)
        self.nav(x, 417, "methods", "M", "Design and interpretation", 241)
        self.nav(x, 438, "scale", "S", "Training and evaluation sizes", 241)
        self.nav(x, 459, "key", "K", "A guide to the measures", 241)
        self.block(LEFT, 484, BODY, 55, INK)
        self.text(
            LEFT + 15,
            505,
            "Teal values are measured here. Grey values appear in the paper.",
            10.8,
            "Bold",
            WHITE,
        )
        self.text(
            LEFT + 15,
            525,
            "A completed adapted study can disagree with the published result. Differences in training and sample size affect the estimates.",
            9.5,
            "Body",
            "#E2F1F1",
            width=BODY - 30,
        )

    def nav(self, x, y, key, number, name, width):
        self.text(x, y, number, 9, "Bold", TEAL)
        self.text(x + 26, y, name, 10, "Body", INK, width=width - 28)
        self.c.linkRect(name, key, (x, H - y - 4, x + width, H - y + 12), relative=0, thickness=0)

    def essays(self, blocks, top=131, dy=94):
        for j, (heading, body) in enumerate(blocks):
            y = top + j * dy
            self.block(LEFT, y - 5, BODY, 0.5, LINE)
            self.text(LEFT, y + 17, heading, 11, "Bold", TEAL, width=191)
            end = self.paragraph(LEFT + 210, y + 17, BODY - 220, body, 10.6, 15)
            if end > min(y + dy, H - 33):
                raise ValueError((heading, end))

    def methods(self):
        self.start("methods", "Methods", "Design and interpretation")
        self.headline(
            "What the comparison can establish",
            "The public source provides the manuscript and plotted coordinates. New simulations and model fits provide the measured values.",
        )
        self.essays(
            [
                (
                    "What changes",
                    "The reduced study keeps the model widths, layer counts, feature limits, data-generating families and seed identifiers. Each schedule uses 5% of the updates and targets 16,000 feature cells per update instead of 350,000. The change affects both the number and diversity of training tasks.",
                ),
                (
                    "What stays paired",
                    "Methods share case identifiers and training data. Predictive comparisons also check held-out rows where recorded. The subset was fixed before scoring. Additional replications at fixed weights are reported separately and leave every row on the initial grid unchanged.",
                ),
                (
                    "How to read a cell",
                    "The upper line in teal shows the independent result. The lower line in grey shows the paper. An ellipsis marks an unavailable result. A dash means the paper gives no value for that method. Brackets enclose 95% bootstrap intervals unless the table specifies another summary.",
                ),
                (
                    "What remains unknown",
                    "The public materials do not specify the mapping from case descriptions to random seeds or the original design D weights. Our fixed, documented choices can change individual observations. Rounded agreement is limited evidence. A small result here may reflect shorter training, and overlapping intervals do not establish equivalence.",
                ),
                (
                    "How to verify the numbers",
                    "The accompanying report stores unrounded estimates and dataset counts in comparison.csv. The case manifest, raw records, paired effects and replay commands are in the reproduction package. The rebuilt manuscript preserves the original results. All new values in these pages come from the separate adapted study.",
                ),
            ],
            top=131,
            dy=83,
        )

    def terms(self):
        self.start("key", "Measures", "A guide to the measures")
        self.headline(
            "A guide to the measures",
            "Higher is better for discrimination, power and recovery. Lower is better for error, likelihood loss and false discoveries.",
        )
        self.essays(
            [
                (
                    "Variable ranking",
                    "AUPRC is computed as average precision, a summary of how early true variables appear in the ranking. AUROC is the area under the receiver operating characteristic curve. A ranking can be strong even when few predicted probabilities clear a decision threshold.",
                ),
                (
                    "Variable selection",
                    "A posterior inclusion probability (PIP) estimates the chance that a variable is active. The median probability model (MPM) keeps those exceeding one half. Exact recovery means selecting all and only the active variables. The true positive rate counts the fraction found.",
                ),
                (
                    "False discoveries",
                    "The false discovery proportion (FDP) is the fraction of selected variables that are inactive, defined as zero for an empty set. Its expectation is the false discovery rate (FDR). The false positive rate (FPR) uses all inactive variables as its denominator.",
                ),
                (
                    "Prediction",
                    "Bayesian model averaging (BMA) averages predictions over sampled feature sets. RMSE is the square root of the mean squared test error. An oracle receives the true active features. CRPS compares a predictive distribution with the realized response.",
                ),
                (
                    "Uncertainty",
                    "We resample datasets 2,000 times for most confidence intervals. Table 9 resamples settings. Each paired comparison keeps both method scores together. These intervals condition on the fitted weights. Table 11 separately measures variation across the three initializations.",
                ),
            ],
            top=131,
            dy=83,
        )

    def scale(self):
        self.start("scale", "Methods", "Training and evaluation sizes")
        self.headline(
            "Training and evaluation sizes",
            "The complete reduced design uses 52,000 updates over 17 training schedules. The two checkpoints of the small GP network share one schedule.",
        )
        self.block(LEFT, 120, BODY, 27, INK)
        columns = [
            (10, "Model or experiment"),
            (279, "Fits"),
            (410, "Paper steps per fit"),
            (557, "Adapted steps per fit"),
            (757, "Adapted milestones"),
        ]
        for d, word in columns:
            self.text(LEFT + d, 138, word, 9, "Bold", WHITE, "right" if d > 10 else "left")
        for j, row in enumerate(
            [
                ("Main, three training seeds", 3, "80,000", "4,000", "4,000"),
                ("Large", 1, "120,000", "6,000", "6,000"),
                ("Prior ablation", 1, "80,000", "4,000", "4,000"),
                ("Interaction weights", 9, "40,000", "2,000", "2,000"),
                ("Paired knockoff model", 1, "50,000 to 60,000", "3,000", "3,000"),
                ("Gaussian process, small", 1, "100,000", "5,000", "1,250 and 5,000"),
                ("Gaussian process, large", 1, "80,000", "4,000", "4,000"),
            ]
        ):
            y = 147 + j * 24
            if j % 2 == 0:
                self.block(LEFT, y, BODY, 24, PALE)
            for v, (d, _) in zip(row, columns, strict=True):
                self.text(
                    LEFT + d,
                    y + 16,
                    v,
                    9.5,
                    "Bold" if d == 557 else "Body",
                    TEAL if d == 557 else TEXT,
                    "right" if d > 10 else "left",
                )
        self.essays(
            [
                (
                    "Testing sample",
                    "All simulation settings remain in the balanced panel. Main, low-dimensional, support and known-truth grids use five replicates per setting. The interaction and knockoff studies use twenty. Real responses use ten, and the two costly prediction studies use one.",
                ),
                (
                    "Numerical references",
                    "Each GP checkpoint uses the same first 500 exact tasks. Calibration uses the first 1,000 tasks. Full-scale toy calculations, moment checks, prior audits and source-data checks are shared with the original-scale evaluation.",
                ),
                (
                    "Training data volume",
                    "At the generated shapes, the reduced design contains 346,651 training tasks and about 1.38 billion input cells. The original plan contains 148.24 million tasks and 364.07 billion cells. The cell ratio alone cannot predict wall time.",
                ),
            ],
            top=337,
            dy=70,
        )

    def prior(self):
        self.start("t14", "Table 14    /    Experimental setup", "Table 14  /  Prior specification", 39)
        self.headline(
            "The meta-prior used to generate training tasks",
            "Table 14 defines how training data are sampled. The reduced schedule advances the same curriculum according to the fraction of updates completed.",
        )
        items = [
            (
                "Rows and predictors",
                "Sample 50–1,000 rows on a log scale. Use 50%–90% for context. Draw five or more predictors up to 50, 200 and 500 in successive thirds of training.",
            ),
            (
                "Active set",
                "Use a beta–Bernoulli distribution capped at 40 active features. Redraw an empty set with probability 0.9. Place active features at random positions.",
            ),
            (
                "Covariates",
                "Choose independent, autoregressive, block-correlated or latent-factor Gaussian inputs with equal probability. Apply one of five marginal transformations per column and standardize.",
            ),
            (
                "Function families",
                "Sparse neural network 30%, additive 12%, additive plus pairwise 12%, trees 10%, Gaussian process 10%, linear 14% and interaction-only 12%. The weights sum to one.",
            ),
            (
                "Weak effects",
                "In half of the tasks, magnitudes are log-uniform between 0.1 and 1. Other tasks use a uniform distribution from 0.3 to 1. The ablation disables the weak regime.",
            ),
            (
                "Effect check",
                "Estimate total effects on 256 reference draws. For non-GP tasks, redraw the function if any effect falls below 0.01. After four failures freeze weak variables at zero and update the active set.",
            ),
            (
                "Noise and response",
                "Sample the signal-to-noise ratio on a log scale from 0.25 to 20. Gaussian noise has weight 60%, Student noise with three degrees of freedom 20%, and heteroscedastic noise 20%. Use context statistics to standardize the response.",
            ),
            (
                "Ablation",
                "Remove the interaction-only family and include main effects for all variables in the pairwise family. The six remaining weights, in the order above, are 40%, 15%, 15%, 10%, 10% and 10%.",
            ),
        ]
        for j, (name, body) in enumerate(items):
            y = 119 + j * 53
            if j % 2 == 0:
                self.block(LEFT, y, BODY, 53, PALE)
            self.text(LEFT + 10, y + 22, name, 10, "Bold", TEAL)
            end = self.paragraph(LEFT + 161, y + 16, BODY - 173, body, 9.8, 13.6)
            if end > y + 60:
                raise ValueError(name)

    def table(self, i, start=0, stop=None, part=""):
        title, heading, columns, rel, note, extra = DESIGN[i]
        key = "t" + str(i) + ("b" if start else "")
        self.start(key, f"Table {i:02d}    /    {SHORT[i]}", f"Table {i}  /  {title}{part}", PAGE[i])
        self.text(LEFT, 65, title + part, 22, "BookB", INK, width=BODY)
        sect = self.section("table", i)
        used, total = int(sect["points_observed"]), int(sect["points_requested"])
        self.text(LEFT, 91, "Adapted run", 9.4, "Bold", TEAL)
        self.text(LEFT + 83, 91, "above", 9, "Body", MUTED)
        self.text(LEFT + 126, 91, "Published", 9.4, "Body", MUTED)
        self.text(LEFT + 180, 91, "below", 9, "Body", MUTED)
        self.text(LEFT + 231, 91, "…  Unavailable      –  Not reported", 9, "Body", MUTED)
        self.text(
            W - LEFT,
            91,
            f"{used} of {total} table estimates available",
            9,
            "Bold",
            TEAL if used == total else RUST,
            "right",
        )
        rows = self.rows[i][start:stop]
        heights = min(34, 377 / len(rows))
        size = min(9.6, 0.385 * heights)
        widths = [v * BODY / sum(rel) for v in rel]
        y = 104
        x = LEFT
        self.block(LEFT, y, BODY, 26, INK)
        for j, (s, w) in enumerate(zip([heading, *columns.split("|")], widths, strict=True)):
            self.text(
                x + 7 if not j else x + w / 2,
                y + 16.8,
                s,
                9.1,
                "Bold",
                WHITE,
                "left" if not j else "center",
                w - 11,
            )
            x += w
        y += 26
        for j, (name, cells) in enumerate(rows):
            if j % 2 == 0:
                self.block(LEFT, y, BODY, heights, PALE)
            is_model = any(
                x in name for x in ("SelectPFN", "Ablation", "Standard prior", "Small,", "Large,", "Mean ±")
            )
            self.text(
                LEFT + 7,
                y + heights / 2 + size * 0.31,
                name,
                size,
                "Bold" if is_model else "Body",
                INK,
                "left",
                widths[0] - 13,
            )
            x = LEFT + widths[0]
            for w, (a, b) in zip(widths[1:], cells, strict=True):
                if a == NA and b == NA:
                    self.text(x + w / 2, y + heights / 2 + size * 0.3, NA, size, "Body", MUTED, "center")
                else:
                    cy = y + heights * 0.5
                    self.text(
                        x + w / 2,
                        cy - size * 0.22,
                        a,
                        size,
                        "Bold",
                        TEAL if a != MISSING else RUST,
                        "center",
                        w - 6,
                    )
                    self.text(x + w / 2, cy + size * 0.89, b, size * 0.95, "Body", MUTED, "center", w - 6)
                    self.expected.append((len(self.pages) - 1, b))
                    if a != MISSING:
                        self.expected.append((len(self.pages) - 1, a))
                x += w
            y += heights
        self.block(LEFT, y, BODY, 0.55, LINE)
        room = H - 40 - y
        if room < 103:
            y += 13
            end1 = self.paragraph(LEFT, y, BODY * 0.49, note, 8.25, 10.2, MUTED)
            end2 = self.paragraph(LEFT + BODY * 0.51, y, BODY * 0.49, extra, 8.25, 10.2, MUTED)
            if max(end1, end2) > H - 32:
                raise ValueError((title, room, end1, end2))
        else:
            y += 27
            self.text(LEFT, y, "Reading the comparison", 12.3, "BookB", INK)
            y = self.paragraph(LEFT, y + 21, BODY, note, 10, 14)
            y = self.paragraph(LEFT, y + 4, BODY, extra, 10, 14)
            if y > H - 31:
                raise ValueError((title, room, y))
            if y < H - 95:
                self.block(LEFT, y + 5, BODY, 34, PALE)
                self.text(LEFT + 12, y + 26, self.case_note(i), 9.2, "Body", INK, width=BODY - 24)

    def case_note(self, i):
        sec = self.section("table", i)
        if i in [4, 18, 19]:
            return "Replicates cover the same three predictor counts, three correlations and two signal-to-noise ratios at each sample size."
        if i == 6:
            return f"{sec['thresholds_outside_grid']} fitted thresholds fall outside the grid. This leaves {sec['unavailable_bounds']} published interval endpoints without a comparable estimate."
        if i == 7:
            return "Each complete adapted row uses 500 held-out tasks with six to twelve predictors and a 27-point hyperparameter grid."
        if i == 11:
            return "The seed-0 model is the standard-width model used throughout the other tables."
        if i == 13:
            return "We verified the pairing of the observed and permuted columns and held-out outcomes for the real-response comparison."
        if i == 8:
            return "Table 8 uses equal-mass bins. Figure 4 uses fixed-width bins. A low error here can coexist with larger deviations in small strata."
        if i == 9:
            return "A single replicate in each setting gives a noisier estimate of worst-case performance and the number of ratios above 1.05."
        if i == 5:
            pairs = [
                r
                for r in read(self.folder / "paired_effects.csv")
                if (r["study"], r["method"], r["reference"], r["metric"], r["group"])
                == ("main", "main-0", "ablation", "auprc", "all")
            ]
            if pairs:
                v = pairs[0]
                return f"Standard prior minus ablation on {int(v['pairs']):,} paired cases gives {float(v['estimate']):+.4f} AUPRC, with a 95% interval of [{float(v['lo']):+.4f}, {float(v['hi']):+.4f}]."
        if i in (15, 20, 2):
            return "The p-values quantify evidence against a zero paired difference. The effect sizes and their intervals show the direction and magnitude."
        return "Numerical coverage counts measured entries. An estimate can be measured and still differ substantially from its published value."

    def figure(self, i):
        sec = self.section("figure", i)
        n, total = sec["points_observed"], sec["points_requested"]
        self.start(
            "f" + str(i),
            f"Figure {i:02d}    /    {n} of {total} points measured",
            f"Figure {i}  /  {sec['label']}",
        )
        source = self.folder / "figures" / f"figure-{i}.svg"
        with fitz.open(source) as image:
            page = image[0]
            ratio = page.rect.height / page.rect.width
            # Keep original curves and text as vectors through the final composition.
            w = min(BODY, 388 / ratio)
            y = 47 + (388 - w * ratio) * 0.5
            x = (W - w) * 0.5
            self.figures.append((len(self.pages) - 1, source, fitz.Rect(x, y, x + w, y + w * ratio)))
        self.block(LEFT, 455, BODY, 80, PALE)
        self.text(LEFT + 14, 476, "Reading the figure", 10.6, "Bold", TEAL)
        end = self.paragraph(LEFT + 14, 497, BODY - 30, FIG_NOTES[i], 10, 14)
        if end > 549:
            raise ValueError(end)

    def create(self, path):
        self.contents()
        self.methods()
        self.scale()
        self.terms()
        for i in range(1, 21):
            if i == 14:
                self.prior()
            elif i == 15:
                self.table(i, 0, 13, "  ·  Main")
                self.table(i, 13, None, "  ·  Large")
            elif i == 17:
                self.table(i, 0, 10, "  ·  Observable")
                self.table(i, 10, None, "  ·  Latent")
            else:
                self.table(i)
            if i in FIG_AT:
                self.figure(FIG_AT[i])
        self.c.save()
        with fitz.open(path) as dst:
            for j, s, area in self.figures:
                with fitz.open(s) as src, fitz.open("pdf", src.convert_to_pdf()) as pdf:
                    dst[j].show_pdf_page(area, pdf, 0, keep_proportion=True)
            dst.set_toc([[1, v["label"], v["page"]] for v in self.pages])
            dst.save(path.with_suffix(".checked.pdf"), garbage=4, deflate=True, no_new_id=True)
        return path.with_suffix(".checked.pdf")

    def verify(self, file):
        with fitz.open(file) as check:
            if len(check) != 32 or len(check.get_toc()) != len(self.pages):
                raise ValueError("Navigation")
            text = [" ".join(page.get_text().split()) for page in check]
            issues = [(i + 1, t) for i, t in self.expected if t not in text[i]]
            if issues:
                raise ValueError(("Missing text", issues[:12]))
            for i, page in enumerate(check):
                if any(
                    x["kind"] == fitz.LINK_GOTO and not 0 <= x["page"] < len(check)
                    for x in page.get_links()
                ):
                    raise ValueError("Broken page link")
                if any(
                    b[0] < -0.2 or b[1] < -0.2 or b[2] > W + 0.2 or b[3] > H + 0.2
                    for b in page.get_text("blocks")
                ):
                    raise ValueError(("Clipped text", i))
            links = sum(v["kind"] == fitz.LINK_GOTO for v in check[0].get_links())
            if links != 29:
                raise ValueError(("Contents", links))
            return dict(
                title=FILE,
                pages=len(check),
                bookmarks=len(self.pages),
                contents_links=links,
                numerical_entries=len(self.keys),
                measured_entries=sum(bool(z["measured"]) for z in self.keys),
                checked_cell_strings=len(self.expected),
                smallest_table_font=round(self.smallest, 2),
                plots=len(self.figures),
                plot_points=sum(
                    int(r["points_observed"]) for r in self.sections if r["section"] == "figure"
                ),
                source_sha256=checksum(self.folder / "comparison.csv"),
                pdf_sha256=checksum(file),
                sections=self.pages,
            )


SHORT = {
    i: k
    for i, k in enumerate(
        [
            "Selection on the main grid",
            "The large model versus controls",
            "Low-dimensional comparison",
            "Support recovery highlights",
            "Prior ablation",
            "Interaction weights",
            "Exact GP posterior",
            "Calibration",
            "Prediction versus TabPFN",
            "Knockoff error and power",
            "Training seeds",
            "Real covariates",
            "Real responses",
            "Training prior",
            "All paired comparisons",
            "Ranking by design",
            "Calibration by stratum",
            "Full support recovery",
            "Prediction versus noise",
            "Low-dimensional contrasts",
        ],
        1,
    )
}
PAGE = dict(enumerate(PAGES, 1))


def build(
    folder=Path("output/budget/report"),
    dest=Path("output/pdf"),
    audit=Path("output/verification/table_companion.json"),
):
    work = Path("tmp/pdfs/comparison")
    work.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
    path = work / FILE
    fonts()
    report = Document(folder, path)
    result = report.create(path)
    proof = report.verify(result)
    result.replace(dest / FILE)
    dump(audit, proof)
    print(
        "Checked",
        proof["pages"],
        "pages and",
        proof["checked_cell_strings"],
        "cell strings",
        proof["pdf_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("output/budget/report"))
    parser.add_argument("--out", type=Path, default=Path("output/pdf"))
    parser.add_argument("--audit", type=Path, default=Path("output/verification/table_companion.json"))
    opt = parser.parse_args()
    build(opt.report, opt.out, opt.audit)
