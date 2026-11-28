#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=4
for arm in c323_avg c323_tiles c438_avg c438_tiles; do
  echo "=== $arm ==="
  nice -n 15 python src/loso.py --feats data/feat_$arm.npz --split-prep \
    --shrink 0.05 --route poscon8 --tag "_$arm" 2>&1 \
    | grep -E "MEAN over|LOSO test-mix"
done
echo "FEATABL_DONE"
