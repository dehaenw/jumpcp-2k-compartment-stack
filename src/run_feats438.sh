#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
# wait until the boosting stage has exited and only the GPU stage is left, so
# the 19-worker extraction is not competing with it for cores
while [ "$(grep -c '95215 images' logs/stack1.log)" -lt 2 ]; do sleep 20; done
echo "boosting stage finished, starting extraction"
python src/extract_features_500.py --per-tile --workers 18 \
  --out $PWD/data/features_train_500_c438.npz 2>&1
echo "FEATS438_DONE"
