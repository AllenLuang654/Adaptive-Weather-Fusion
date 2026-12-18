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
    "$python_bin" src/test_revision.py
    "$python_bin" src/test_spatial.py
    "$python_bin" src/test_controls.py
    "$python_bin" src/study.py smoke
    "$python_bin" src/study.py T Z F
    "$python_bin" src/benchmark.py
    "$python_bin" src/latitude.py calculate
    "$python_bin" src/expand.py forward TZ
    "$python_bin" src/expand.py factorial TZ
    "$python_bin" src/diagnostics.py
    "$python_bin" src/revision_stats.py pack
    "$python_bin" src/spatial.py TZ
    "$python_bin" src/structure.py
    "$python_bin" src/spatial_report.py pack
    "$python_bin" src/recalibrate.py
    "$python_bin" src/fine_data.py
    "$python_bin" src/controls.py TZ
    "$python_bin" src/controls.py thin
    "$python_bin" src/fine_fit.py
    "$python_bin" src/fine_baseline.py
    "$python_bin" src/control_report.py pack
    "$python_bin" src/size_control.py pack
    ;;
  report) "$python_bin" src/revision_stats.py ;;
  *) echo "Usage: bash reproduce.sh [all|report]" >&2; exit 2 ;;
esac
"$python_bin" src/summary.py
"$python_bin" src/plots.py
"$python_bin" src/tables.py
"$python_bin" src/latitude.py
"$python_bin" src/counts.py
"$python_bin" src/revision_figures.py
"$python_bin" src/check_report.py
"$python_bin" src/spatial_report.py
"$python_bin" src/spatial_plots.py
if [[ "${1:-all}" == report ]]; then
  "$python_bin" src/control_report.py
  "$python_bin" src/size_control.py
fi
"$python_bin" src/control_plots.py
"$python_bin" src/check_controls.py
