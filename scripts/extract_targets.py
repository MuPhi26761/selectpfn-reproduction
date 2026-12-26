"""Separate published paper ledger. Never imported by training, generators or evaluators."""

import csv
import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

ID = {
    "SelectPFN": "main-0",
    "SelectPFN-L": "large",
    "Group-MCP NN": "group",
    "Sparse BNN": "sparse",
    "LassoNet": "lassonet",
    "LinearPFN": "linear",
    "TabPFN + perm. imp.": "tab_perm",
    "TabPFN + SHAP": "tab_shap",
    "Elastic net": "enet",
    "HSIC-Lasso": "hsic",
    "GP-ARD": "gpard",
    "DC-SIS": "dc",
    "DART": "dart",
    "BART": "bart",
    "Lasso": "lasso",
    "MCP": "mcp",
    "SCAD": "scad",
}
FIELDS = {
    1: "count auprc auroc tpr fdp exact",
    2: "count delta p holm",
    3: "count auprc tpr fdp A B C D",
    4: "main-0_exact main-0_fnr large_exact large_fnr",
    5: "auprc C low_C hit34 exact",
    6: "t50_34 t50_12 det_800 det_1000 auprc",
    7: "mae agreement unambiguous randomized nll_gap",
    8: "ece deviation auprc within",
    9: "bma_tab exceed worst mpm_oracle oracle_tab_s0 crps",
    10: "fdr_10 power_10 fdr_20 power_20 count",
    11: "auprc exact C ece exact_C800",
    12: "count auprc superconduct us_crime tecator topo_2_1 fdp",
    13: "count selected nulls null_share tab_ratio",
    15: "count delta p holm",
    16: "main-0 large dart lasso hsic group tab_perm",
    17: "pairs main-0 large",
    18: "main-0_exact main-0_fnr main-0_fpr large_exact large_fnr large_fpr",
    19: "main-0_bma main-0_oracle large_bma large_oracle ols",
    20: "count delta p holm",
}
PAGES = [23, 23, 24, 25, 26, 28, 28, 29, 30, 31, 31, 32, 32, 39, 57, 57, 58, 58, 59, 59]
NAMES = [
    "Selection",
    "Paired comparisons",
    "Low dimension",
    "Support highlights",
    "Ablation",
    "Prior weight",
    "GP posterior",
    "Calibration",
    "Prediction",
    "Knockoffs",
    "Training seeds",
    "Real covariates",
    "Real responses",
    "Meta-prior",
    "Full paired comparisons",
    "AUPRC by design",
    "Calibration strata",
    "Full support recovery",
    "Prediction vs noise",
    "Low-dimensional comparisons",
]


def clean(v):
    v = v.replace("\\\\", "").replace(r"\ ", " ")
    v = re.sub(r"\\textbf\{([^}]+)\}", r"\1", v)
    v = v.replace(r"\scriptsize", "").replace(r"\dagger", "").replace(r"\ast", "")
    v = (
        v.replace(r"\times10^", "e")
        .replace(r"<10^", "<1e")
        .replace(r"\le", "<=")
        .replace(r"\ge", ">=")
        .replace(r"\omega", "omega")
    )
    v = v.replace(r"\pm", "+/-")
    v = re.sub(r"[\$\{\}\^]", "", v)
    return re.sub(" +", " ", v).strip()


def row_name(i, idx, x):
    if i in (1, 3, 8, 9, 12, 13):
        return ID[x[0]]
    if i in (2, 15, 20):
        return "-vs-".join(ID[s] for s in x[0].split(" - "))
    if i in (4, 18, 19):
        return x[0] + "-" + x[1]
    if i == 5:
        return ("main-0", "ablation")[idx]
    if i == 6:
        return (
            ["omega-00-0"]
            + [f"omega-{w:02d}-{s}" for w in (1, 3, 12, 30) for s in (0, 1)]
            + ["ablation", "large", "main-0", "main-1", "main-2"]
        )[idx]
    if i == 7:
        return ("gp-25k", "gp-100k", "gp-large", "dart", "gpard")[idx]
    if i == 10:
        return "-".join(
            [
                "small" if "<=" in x[0] else "big",
                "exact" if x[1] == "exact" else "second",
                {
                    "SelectPFN (knockoff mode)": "knockoff",
                    "Lasso coef. diff.": "lasso",
                    "RF importance diff.": "rf",
                }[x[2]],
            ]
        )
    if i == 11:
        return f"main-{idx}" if idx < 3 else "mean"
    if i == 17:
        return x[0].replace(">= ", ">=")
    return x[0]


def split_value(raw):
    if raw == "--":
        return {}
    if raw == "not reached" or raw.startswith("<"):
        return {"estimate": raw}
    v = re.fullmatch(
        r"(\d+(?:\.\d+)?(?:e-\d+)?)(?: \[(.*?), (.*?)\]| \((.*?)\)| \+/- (.*)|/(\d+))?",
        raw.replace(",", "") if "[" not in raw else raw,
    )
    if not v:
        raise ValueError(raw)
    return {
        k: x
        for k, x in zip(["estimate", "lo", "hi", "se", "sd", "denominator"], v.groups())
        if x is not None
    }


def main():
    source = Path("reference/arxiv-2610.21950v1.tar.gz")
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "ebb9d11b7ecd020b69ff79875eb6c152937d74d0e9ae0274f08c3a4287d41d0e"
    )
    with tarfile.open(source) as bundle:
        tex = bundle.extractfile("main.tex").read().decode()
    dst = Path("reference")
    dst.mkdir(exist_ok=True)
    raw_tables = []
    targets = []
    for i, block in enumerate(re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", tex, re.S), 1):
        lines = [x for x in block.splitlines() if " & " in x]
        rows = [[clean(v) for v in x.split("&")] for x in lines]
        raw_tables.append(
            dict(
                table=i,
                label=NAMES[i - 1],
                page=PAGES[i - 1],
                header=rows[0],
                rows=rows[1:] if i != 14 else lines[1:],
            )
        )
        if i == 14:
            continue
        fields = FIELDS[i].split()
        for idx, row in enumerate(rows[1:]):
            key = row_name(i, idx, row)
            prefix = {4: 2, 18: 2, 19: 2, 10: 3, 17: 2}.get(i, 1)
            assert len(fields) == len(row) - prefix, (row, fields)
            for field, value in zip(fields, row[prefix:]):
                for statistic, target in split_value(value).items():
                    targets.append(
                        dict(
                            table=i,
                            page=PAGES[i - 1],
                            row=key,
                            metric=field,
                            statistic=statistic,
                            published=target,
                        )
                    )
    assert len(raw_tables) == 20
    assert len(targets) == len({(a["table"], a["row"], a["metric"], a["statistic"]) for a in targets})
    (dst / "tables.json").write_text(json.dumps(raw_tables, indent=2, ensure_ascii=False) + "\n")
    with (dst / "targets.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(targets[0]))
        out.writeheader()
        out.writerows(targets)
    inline = dict(re.findall(r"\\renewcommand\{\\([a-zA-Z]+)\}\{(.*)\}$", tex, re.MULTILINE))
    (dst / "inline.json").write_text(json.dumps(inline, indent=2) + "\n")
    text = "\n".join(line for line in tex.splitlines() if "\\providecommand" not in line)
    used = {k: len(re.findall(r"\\" + k + r"\b", text)) for k in inline}
    (dst / "inline_usage.json").write_text(json.dumps(used, indent=2) + "\n")
    print(len(inline), "macros,", len(targets), "individual targets.", Counter(a["table"] for a in targets))


if __name__ == "__main__":
    main()
