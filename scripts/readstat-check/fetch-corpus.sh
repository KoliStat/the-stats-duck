#!/usr/bin/env bash
#
# Download public SAS, SPSS and Stata files into a directory: the test files of
# pandas, haven, pyreadstat and ReadStat, and the XPT files below 2 MB of two
# CDISC repositories. About 740 files, 120 MB.
#
# The files belong to their projects. Do not commit them.
#
# Usage:
#   bash scripts/readstat-check/fetch-corpus.sh build/readstat-corpus
#
# Needs: git with partial clone, the GitHub CLI (gh), and Python.

set -euo pipefail

dir="${1:?usage: fetch-corpus.sh <directory>}"
mkdir -p "$dir"
cd "$dir"

# Some directories of a repository.
sparse() { # repository, name, directories...
  local repository="$1" name="$2"
  shift 2
  git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$repository.git" "$name"
  git -C "$name" sparse-checkout set "$@"
}

# The XPT files below 2 MB of a repository.
small_xpt() { # repository, name, branch
  git clone -q --depth 1 --filter=blob:none --no-checkout "https://github.com/$1.git" "$2"
  gh api "repos/$1/git/trees/$3?recursive=1" | python -c '
import json, sys
for t in json.load(sys.stdin)["tree"]:
    if t["path"].lower().endswith(".xpt") and t["size"] < 2 * 2**20:
        sys.stdout.buffer.write(("/" + "".join(chr(92) + c if c in "[]*?!# " else c for c in t["path"]) + "\n").encode())
' | git -C "$2" sparse-checkout set --no-cone --stdin
  git -C "$2" checkout -q
}

sparse pandas-dev/pandas pandas pandas/tests/io/sas/data pandas/tests/io/data/spss pandas/tests/io/data/stata
sparse tidyverse/haven haven tests/testthat inst/examples
sparse Roche/pyreadstat pyreadstat test_data
sparse WizardMac/ReadStat readstat resources
small_xpt phuse-org/phuse-scripts phuse master
small_xpt cdisc-org/sdtm-adam-pilot-project cdisc master

find . -type f \( -iname '*.sas7bdat' -o -iname '*.xpt' -o -iname '*.sav' -o -iname '*.zsav' -o -iname '*.por' -o -iname '*.dta' \) | wc -l
