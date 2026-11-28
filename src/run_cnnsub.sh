#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
while ! grep -q "RUNFINALCNN_DONE" logs/finalcnn.log 2>/dev/null; do sleep 20; done
export OMP_NUM_THREADS=6

echo "=== 1. the submission bundle, seven members ==="
python src/train_final.py --cnn models/final_cnn.pt 2>&1 \
  | grep -vE "inner-val" | tail -8

echo "=== 2. the same bundle without source 2, for verification ==="
python src/train_final.py --exclude source_2 --cnn models/final_cnn_no_source_2.pt 2>&1 \
  | grep -vE "inner-val" | tail -8

echo "=== 3. does cnn_predict match the code the CNN was measured with ==="
python src/verify_cnn.py 2>&1

echo "=== 4. end to end on the held-out fold ==="
python src/verify_submission.py 2>&1 \
  | grep -vE "RegionProp|rat = |^ *float\(|^ *eqd ="

echo RUNCNNSUB_DONE
