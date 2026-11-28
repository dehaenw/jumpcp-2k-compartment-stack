#!/bin/bash
# 1. does source-homogeneous batching help?   2. long schedule on the winner
# 3. feature model with scores saved          4. ensemble the two
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env

echo "=== [1/4] batch-sampling=source, pixel_norm=center+scale (ep=12) ==="
python src/train_cnn.py --mode structural --epochs 12 --eval-every 12 \
    --pixel-norm center+scale --batch-sampling source --tag _g_srcbatch 2>&1

SAMP=$(python - <<'PY'
import json, os
ROOT = "$PWD/data"
def proxy(f):
    p = os.path.join(ROOT, f)
    return json.load(open(p))["proxy"] if os.path.exists(p) else -1.0
rand = proxy("cnn_structural_g_center-scale_s0.json")
srcb = proxy("cnn_structural_g_srcbatch_s0.json")
print("source" if srcb > rand else "random")
PY
)
echo "=== [2/4] long schedule: batch-sampling=$SAMP, 40 epochs ==="
python src/train_cnn.py --mode structural --epochs 40 --eval-every 10 \
    --pixel-norm center+scale --batch-sampling "$SAMP" --tag _long 2>&1

echo "=== [3/4] feature model (descriptors only), scores saved ==="
python src/train_molhead.py --mode structural --no-ecfp --no-moa \
    --save-scores --tag _desc 2>&1

echo "=== [4/4] ensemble ==="
python src/ensemble.py --cnn data/cnn_structural_long_s0_scores.npz \
    --feat data/molhead_structural_desc_s0_scores.npz 2>&1
echo "=== ALL DONE ==="
