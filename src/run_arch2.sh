#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
run() { a=$1; shift
  nice -n 5 python src/stack.py --models mlp15 --alias "$a" "$@" 2>&1 | tail -1
  echo "=== $a ==="
  nice -n 15 python src/blend.py --step 1.0 --nested --models "$a" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"; }
run mdr06 --drop 0.6
run mdr07 --drop 0.7
run mdr05n --drop 0.5 --noise 0.10
run mdr06w512 --drop 0.6 --width 512
echo "ARCH2_DONE"
