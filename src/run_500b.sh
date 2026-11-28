#!/bin/bash
# Per-route preprocessing: centred features for the 8-class control model,
# whitened for the 301-class target model. Derived from the 500px ablation,
# where whitening helps TARGET and hurts POSCON.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "LOSO500 DONE" logs/loso500.log; do sleep 15; done
F=data/features_train_500.npz
for sh in 0.2 0.05; do
  echo "=== 500px split-prep: centre for controls, whitened(shrink=$sh) for target ==="
  python src/loso.py --feats "$F" --norm center --whiten source-layout --shrink "$sh" \
      --route poscon8 --split-prep --tag "_500_sh$sh" 2>&1
done
echo "=== SPLIT DONE ==="
