#!/bin/bash
# Feature-side 301-way specialist, then compose everything into one predictor.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "SPEC DONE" logs/spec.log; do sleep 20; done

SPEC="--plates target --select target --class-weight none --save-scores"
for cfg in "structural:--no-ecfp --no-moa:desc" "structural::all" "linear::lin"; do
  mode="${cfg%%:*}"; rest="${cfg#*:}"; blocks="${rest%%:*}"; nm="${rest##*:}"
  echo "=== feature specialist: mode=$mode blocks=$nm ==="
  python src/train_molhead.py --mode "$mode" $blocks $SPEC --epochs 60 \
      --tag "_spec_$nm" 2>&1
done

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
echo "=== compose ==="
echo "cnn specialist : $CNN_SPEC"
echo "feat specialist: $FEAT_SPEC"
python src/compose.py \
  --cnn-gen  data/cnn_structural_aug12_s0_scores.npz \
  --feat-gen data/molhead_structural_desc_s0_scores.npz \
  --cnn-spec "$CNN_SPEC" --feat-spec "$FEAT_SPEC" 2>&1
echo "=== SPEC2 DONE ==="
