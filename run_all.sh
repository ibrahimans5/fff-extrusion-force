#!/usr/bin/env bash
# Reproduce every number and figure from the data tables (~45 min from scratch).
# Usage: bash run_all.sh            reuse finished folds
#        bash run_all.sh --fresh    delete previous results first
set -euo pipefail
cd "$(dirname "$0")"
[[ "${1:-}" == "--fresh" ]] && rm -rf results/full_tuned
python3 run_lomo.py
python3 score.py results/full_tuned
python3 plots.py results/full_tuned
python3 summary_figure.py
