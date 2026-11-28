#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
run() { a=$1; m=$2; shift 2
  nice -n 5 python src/stack.py --models "$m" --alias "$a" "$@" 2>&1 | tail -1
  echo "=== $a ($m $*) ==="
  nice -n 15 python src/blend.py --step 1.0 --nested --models "$a" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"; }
run mdr08  mlp15 --drop 0.8
run mdr085 mlp15 --drop 0.85
# heavier dropout may want a longer schedule
run mdr07e30 mlp30 --drop 0.7
run mdr08e30 mlp30 --drop 0.8
echo "ARCH3_DONE"
