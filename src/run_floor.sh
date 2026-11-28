#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
for f in 0.01 0.03 0.1 0.3; do
  python src/loso.py --split-prep --shrink 0.05 --eig-floor $f 2>&1 | grep -E "LOSO test-mix|MEAN over|range"
  echo "--- floor $f above ---"
done
echo "FLOOR_SWEEP_DONE"
