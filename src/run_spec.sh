#!/bin/bash
# 301-way TARGET specialist on JUMP-Target plates only (21k images, 13 s/epoch).
# Source-homogeneous batching helped the generalist's POSCON but HURT its TARGET,
# so it has to be re-tested here rather than assumed.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
AUG="--gain-sd 0.2 --off-sd 0.1 --chan-drop 0.1 --label-smooth 0.1"
COMMON="--plates target --select target --class-weight none --mode structural
        --pixel-norm center+scale"
for cfg in "15:random:aug" "15:source:aug" "40:random:aug" "40:random:none" "80:random:aug"; do
  ep="${cfg%%:*}"; rest="${cfg#*:}"; samp="${rest%%:*}"; aug="${rest##*:}"
  extra=""; [ "$aug" = "aug" ] && extra="$AUG"
  echo "=== specialist: ${ep}ep ${samp}-batched aug=${aug} ==="
  python src/train_cnn.py $COMMON --epochs "$ep" --eval-every "$ep" \
      --batch-sampling "$samp" $extra --tag "_spec_${ep}_${samp}_${aug}" 2>&1
done
echo "=== SPEC DONE ==="
