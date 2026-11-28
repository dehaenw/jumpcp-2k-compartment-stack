#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=3
nice -n 5 python src/train_final.py --exclude source_2 2>&1 | grep -vE "inner-val" | tail -6
nice -n 5 python src/verify_submission.py 2>&1 | grep -vE "RegionProp|rat = |^ *float\(" 
echo "RUNVERIFY_DONE"
