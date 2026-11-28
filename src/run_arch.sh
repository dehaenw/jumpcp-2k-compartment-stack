#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
run() {  # alias, then stack.py flags
  a=$1; shift
  nice -n 5 python src/stack.py --models mlp15 --alias "$a" "$@" 2>&1 | tail -1
  echo "=== $a ==="
  nice -n 15 python src/blend.py --step 1.0 --nested --models "$a" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"
}
run mw2048 --width 2048
run md3    --width 1024 --depth 3
run mn010  --noise 0.10
run mn020  --noise 0.20
run mmx02  --mixup 0.2
run mdr05  --drop 0.5
echo "ARCH_DONE"
