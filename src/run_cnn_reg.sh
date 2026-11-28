#!/bin/bash
# The 40-epoch run peaked at epoch 10 and lost 0.025 by epoch 20: the model
# memorises 2000 classes from ~41 images each. Does augmentation aimed at the
# actual nuisance (per-channel gain/offset, i.e. staining and exposure) plus
# label smoothing buy back the longer schedule?
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "ALL DONE" logs/cnn_long.log; do sleep 15; done

AUG="--gain-sd 0.2 --off-sd 0.1 --chan-drop 0.1 --label-smooth 0.1"
for ep in 12 24; do
  echo "=== photometric aug + label smoothing, ${ep} epochs ==="
  python src/train_cnn.py --mode structural --epochs "$ep" --eval-every "$ep" \
      --pixel-norm center+scale --batch-sampling source $AUG --tag "_aug${ep}" 2>&1
done
echo "=== ensemble with the best augmented CNN ==="
BEST=$(python - <<'PY'
import json, glob, os
cands = glob.glob("$PWD/data/cnn_structural_*_s0.json")
best = max(cands, key=lambda f: json.load(open(f))["proxy"])
print(best.replace(".json", "_scores.npz").replace("$PWD/", ""))
PY
)
echo "best CNN scores: $BEST"
python src/ensemble.py --cnn "$BEST" \
    --feat data/molhead_structural_desc_s0_scores.npz 2>&1
echo "=== REG DONE ==="
