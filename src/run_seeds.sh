#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "BLENDS2_DONE" logs/blends2.log 2>/dev/null; do sleep 20; done
# three seeds were worth +0.007 test mix at no cost in tuning; find where it flattens
for sd in 3 4 5 6; do nice -n 5 python src/stack.py --models mlp15 --seed $sd 2>&1 | tail -1; done
for k in 4 5 7; do
  m="mlp15"; for i in $(seq 1 $((k-1))); do m="$m+mlp15s$i"; done
  echo "=== $k seeds ==="
  nice -n 15 python src/blend.py --step 0.2 --nested \
    --models "lda,hgb,$m" 2>&1 | grep -E "per-subset|LOSO test-mix"
done
echo "SEEDS_DONE"
