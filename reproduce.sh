#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
export WB_CACHE="${WB_CACHE:-$PWD/data}"
case "${1:-all}" in
  all)
    "$python_bin" src/fetch.py download supp
    "$python_bin" src/prepare.py T Z climate F
    "$python_bin" src/check_data.py
    "$python_bin" src/test_study.py
    "$python_bin" src/study.py smoke
    "$python_bin" src/study.py T Z F
    "$python_bin" src/benchmark.py
    "$python_bin" src/latitude.py calculate
    ;;
  report) ;;
  *) echo "Usage: bash reproduce.sh [all|report]" >&2; exit 2 ;;
esac
"$python_bin" src/summary.py
"$python_bin" src/plots.py
"$python_bin" src/tables.py
"$python_bin" src/latitude.py
"$python_bin" src/counts.py
