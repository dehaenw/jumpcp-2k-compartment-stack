#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "SEEDS2_DONE" logs/seeds2.log 2>/dev/null; do sleep 20; done
for sd in 1 2; do nice -n 5 python src/stack.py --models mlp15-alt --seed $sd 2>&1 | tail -1; done
echo "=== both MLP members seed-averaged ==="
nice -n 15 python src/blend.py --step 0.2 --nested \
  --models "lda,hgb,mlp15+mlp15s1+mlp15s2,mlp15-alt+mlp15-alts1+mlp15-alts2" 2>&1 \
  | grep -E "per-subset|LOSO test-mix|nested share"
echo "ALTSEEDS_DONE"
