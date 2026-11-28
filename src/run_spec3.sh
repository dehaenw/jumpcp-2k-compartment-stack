#!/bin/bash
# 15 epochs beat 40 (TARGET 0.0352 vs 0.0182), so the optimum is short and
# unlocated. Evaluate every 3 epochs to get the trajectory instead of guessing,
# and check whether augmentation and capacity matter at the good schedule.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "SPEC2 DONE" logs/spec2.log; do sleep 20; done

AUG="--gain-sd 0.2 --off-sd 0.1 --chan-drop 0.1 --label-smooth 0.1"
COMMON="--plates target --select target --class-weight none --mode structural
        --pixel-norm center+scale --batch-sampling random --epochs 24 --eval-every 3"
echo "=== trajectory: aug ==="
python src/train_cnn.py $COMMON $AUG --tag _spec_traj_aug 2>&1
echo "=== trajectory: no aug ==="
python src/train_cnn.py $COMMON --tag _spec_traj_noaug 2>&1
echo "=== trajectory: aug + heavy regularisation ==="
python src/train_cnn.py $COMMON $AUG --wd 0.2 --drop 0.5 --d-emb 128 \
    --tag _spec_traj_reg 2>&1

CNN_SPEC=$(python - <<'PY'
import json, glob
c = glob.glob("$PWD/data/cnn_structural_spec_*_s0.json")
b = max(c, key=lambda f: json.load(open(f))["target"])
print(b.replace(".json", "_scores.npz"))
PY
)
FEAT_SPEC=$(python - <<'PY'
import json, glob
c = glob.glob("$PWD/data/molhead_*_spec_*_s0.json")
b = max(c, key=lambda f: json.load(open(f))["target"])
print(b.replace(".json", "_scores.npz"))
PY
)
echo "=== re-compose with the best specialists ==="
echo "cnn specialist : $CNN_SPEC"
echo "feat specialist: $FEAT_SPEC"
python src/compose.py \
  --cnn-gen  data/cnn_structural_aug12_s0_scores.npz \
  --feat-gen data/molhead_structural_desc_s0_scores.npz \
  --cnn-spec "$CNN_SPEC" --feat-spec "$FEAT_SPEC" 2>&1
echo "=== SPEC3 DONE ==="
