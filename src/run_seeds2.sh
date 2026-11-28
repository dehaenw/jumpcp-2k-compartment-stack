#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "SEEDS_DONE" logs/seeds.log 2>/dev/null; do sleep 20; done
# the same seed-count sweep, but on the four-member stack that is actually best
for k in 1 3 5 7; do
  m="mlp15"; for i in $(seq 1 $((k-1))); do m="$m+mlp15s$i"; done
  echo "=== four-member stack, $k seeds ==="
  nice -n 15 python src/blend.py --step 0.2 --nested \
    --models "lda,hgb,$m,mlp15-alt" 2>&1 | grep -E "per-subset|LOSO test-mix"
done
echo "SEEDS2_DONE"
