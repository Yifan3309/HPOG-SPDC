#!/usr/bin/env bash
# Regenerate real-machine tables/figures for a given campaign tag.
#   bash motivation_analysis/scripts/m2_postprocess.sh m2
set -euo pipefail
TAG="${1:-m2}"
cd /home/fan/serverless_exp
PY=./.venv-gate/bin/python

PYTHONPATH=code $PY code/realtime/ow_paired_analysis.py --tag "$TAG"
PYTHONPATH=code $PY code/eval/real_perf_table.py --tag "$TAG"
PYTHONPATH=code $PY code/eval/real_breakeven.py \
  --main "results/paper/real_main_paired_${TAG}.json" \
  --out "results/paper/real_breakeven_${TAG}.json"
PYTHONPATH=code $PY paper_workspace/scripts/make_figures.py --tag "$TAG"

echo
echo "---- status ----"
for f in "results/paper/real_main_paired_${TAG}.json" \
         "results/paper/real_perf_table_${TAG}.json" \
         "results/paper/real_breakeven_${TAG}.json"; do
  [ -f "$f" ] && echo "ok  $f" || echo "MISSING $f"
done
