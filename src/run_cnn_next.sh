#!/bin/bash
# Queue behind the first grid: does making training batches homogeneous in
# source -- so train-time BatchNorm statistics match the per-source statistics
# AdaBN installs at test time -- buy what ARM-BN buys?
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
while pgrep -f run_cnn_grid.sh > /dev/null; do sleep 20; done
echo "=== batch-sampling=source, pixel_norm=center+scale (ep=12) ==="
python src/train_cnn.py --mode structural --epochs 12 --eval-every 12 \
    --pixel-norm center+scale --batch-sampling source --tag _g_srcbatch 2>&1
