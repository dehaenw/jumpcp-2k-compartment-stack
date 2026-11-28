#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=16
echo "=== 3. does cnn_predict match the code the CNN was measured with ==="
python src/verify_cnn.py 2>&1
echo "=== 4. end to end on the held-out fold ==="
python src/verify_submission.py 2>&1 \
  | grep -vE "RegionProp|rat = |^ *float\(|^ *eqd ="
echo "=== 5. the container ==="
bash src/run_container.sh 2>&1 | grep -vE "RegionProp|rat = |^ *float\(|^ *eqd ="
echo RUNCNNSUB2_DONE
