#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
# dropout 0.7 was the peak of the sweep (0.3 -> 0.2806, 0.7 -> 0.2887, 0.85 -> 0.2703)
for sd in 0 1 2 3 4 5 6; do
  nice -n 5 python src/stack.py --models mlp15 --alias m7 --drop 0.7 --seed $sd 2>&1 | tail -1
  nice -n 5 python src/stack.py --models mlp15-alt --alias m7a --drop 0.7 --seed $sd 2>&1 | tail -1
done
A="m7"; B="m7a"; for i in 1 2 3 4 5 6; do A="$A+m7s$i"; B="$B+m7as$i"; done
for cfg in "lda,hgb,$A" "lda,hgb,$A,$B" "lda,hgb,$A,$B,mlp15+mlp15s1+mlp15s2"; do
  echo "=== $cfg ==="
  nice -n 15 python src/blend.py --step 0.2 --nested --models "$cfg" 2>&1 \
    | grep -E "per-subset|LOSO test-mix|nested share"
done
echo "FINALMLP_DONE"
