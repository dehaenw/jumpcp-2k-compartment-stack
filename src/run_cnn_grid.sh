#!/bin/bash
# Short-schedule ablation over the two choices the published baselines left on
# the table: per-plate pixel normalisation, and ImageNet initialisation.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
EP=${EP:-12}
for cfg in "none:" "center+scale:" "none:--pretrained" "center+scale:--pretrained"; do
  pn="${cfg%%:*}"; extra="${cfg#*:}"
  tag="_g_${pn/+/-}${extra:+_pre}"
  echo "=== pixel_norm=$pn $extra  (ep=$EP) ==="
  python src/train_cnn.py --mode structural --epochs "$EP" --eval-every "$EP" \
      --pixel-norm "$pn" $extra --tag "$tag" 2>&1
done
