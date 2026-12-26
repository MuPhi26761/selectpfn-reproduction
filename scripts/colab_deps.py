"""Install optional controls only when requested. Keeps stock Colab CUDA PyTorch."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

LINEAR = "97ac4f970df655b12d40a3b4a35fa3b2264ce6dd"


def call(*args):
    print(" ".join(str(a) for a in args), flush=True)
    subprocess.run(args, check=True)


def have(pkg, want):
    try:
        return version(pkg) == want
    except PackageNotFoundError:
        return False


def pip_packages(need):
    packages = {}
    if "lassonet" in need:
        packages.update(lassonet="0.0.20", sortedcontainers="2.4.0")
    if any(v.startswith("tab_") for v in need):
        # The public v2 adapter expects scikit-learn below 1.7.
        packages.update(tabpfn="2.0.9", einops="0.8.1")
        packages["scikit-learn"] = "1.6.1"
        try:
            if int(version("huggingface_hub").split(".")[0]) >= 1:
                packages["huggingface-hub"] = "0.36.0"
        except PackageNotFoundError:
            packages["huggingface-hub"] = "0.36.0"
    reqs = [k + "==" + v for k, v in packages.items() if not have(k, v)]
    if "linear" in need and importlib.util.find_spec("linearpfn") is None:
        reqs.append(f"git+https://github.com/schiekiera/LinearPFN.git@{LINEAR}")
    if reqs:
        # Use a private target directory in the runtime instead of replacing its system packages.
        target = Path(os.environ["PFN_OPTIONAL"])
        target.mkdir(exist_ok=True, parents=True)
        call(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--upgrade",
            "--no-deps",
            "--target",
            str(target),
            *reqs,
        )


def linux_deps(need):
    native = bool({"toy", "gp"} & need)
    r = bool({"lasso", "enet", "mcp", "scad", "bart", "dart"} & need)
    debs = []
    if native and (not shutil.which("c++") or not Path("/usr/lib/x86_64-linux-gnu/liblapack.so").exists()):
        debs += ["g++", "libblas-dev", "liblapack-dev"]
    if r:
        if not shutil.which("Rscript"):
            debs += ["r-base", "r-base-dev"]
        check = '!all(vapply(c("Rcpp","glmnet"),requireNamespace,logical(1),quietly=TRUE))'
        if not shutil.which("Rscript") or subprocess.call(
            ["Rscript", "--vanilla", "-e", f"quit(status=as.integer({check}))"]
        ):
            debs += ["r-cran-rcpp", "r-cran-glmnet", "r-cran-rcppeigen", "gfortran"]
    if debs:
        call("apt-get", "-qq", "update")
        call("apt-get", "-qq", "install", "-y", *debs)
    if r:
        call(
            "Rscript",
            "--vanilla",
            "-e",
            """pkgs <- c("glmnet", "ncvreg", "BART")
missing <- setdiff(pkgs, rownames(installed.packages()))
if(length(missing)) install.packages(missing, repos="https://cloud.r-project.org", Ncpus=2L)
invisible(lapply(pkgs, function(k) {
   stopifnot(requireNamespace(k, quietly=TRUE))
   cat(k, as.character(packageVersion(k)), "\\n")
}))""",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--study", default="auto")
    parser.add_argument("--methods", default="auto")
    parser.add_argument("--profile", default="check")
    args = parser.parse_args()
    if args.stage in ("train", "evaluate", "report") or (args.stage == "all" and args.profile == "check"):
        print("No additional installs required.")
        return
    from selectpfn.bench import STUDIES

    if args.stage == "all":
        need = set(" ".join(STUDIES.values()).split()) | {"toy", "gp"}
    elif args.stage == "numerics":
        need = {"toy", "gp", "dart"} if args.study == "auto" else set(args.study.split(","))
    elif args.stage == "controls":
        need = {"lasso", "rf"} if args.methods == "auto" else set(args.methods.split(","))
    elif args.methods != "auto":
        need = set(args.methods.split(","))
    else:
        selected = STUDIES if args.study == "auto" else args.study.split(",")
        need = set(" ".join(STUDIES[k] for k in selected).split())
    if not os.environ.get("PFN_OPTIONAL"):
        raise RuntimeError("Run from the notebook setup cell.")
    pip_packages(need)
    if platform.system() == "Linux":
        linux_deps(need)
    print("Prepared optional methods", sorted(need))


if __name__ == "__main__":
    main()
