#!/bin/bash
# When the 500px set lands: extract 323 features from four 250px tiles per image,
# then re-run the normalisation ablation on them. The 200px LOSO ablation showed
# the gap to the rank-1 entry is NOT in the preprocessing, so this is the test of
# whether resolution and tiling are where it actually lives.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "DOWNLOAD500 DONE" logs/download_500.log; do sleep 30; done
echo "=== extracting features from 500px tiles ==="
python src/extract_features_500.py --workers 19 2>&1
F=data/features_train_500.npz
for cfg in "center:none:poscon8" "rz-reg:none:poscon8" "rz-reg:source-layout:poscon8" \
           "center:source-layout:poscon8" "rz-reg:source-layout:none"; do
  n="${cfg%%:*}"; r="${cfg#*:}"; w="${r%%:*}"; ro="${r##*:}"
  echo "=== 500px: norm=$n whiten=$w route=$ro ==="
  python src/loso.py --feats "$F" --norm "$n" --whiten "$w" --route "$ro" --tag _500 2>&1
done
echo "=== LOSO500 DONE ==="
