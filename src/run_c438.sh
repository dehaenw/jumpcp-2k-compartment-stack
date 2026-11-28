#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=3
while ! grep -q "FINALMLP_DONE" logs/final_mlp.log 2>/dev/null; do sleep 30; done
F=data/feat_c438_avg.npz
P=_c438
S="--feats $F --prep-tag $P"
nice -n 10 python src/stack.py $S --models lda,lda-alt 2>&1 | tail -1
for sd in 0 1 2 3 4 5 6; do
  nice -n 5 python src/stack.py $S --models mlp15 --alias m7 --drop 0.7 --seed $sd 2>&1 | tail -1
  nice -n 5 python src/stack.py $S --models mlp15-alt --alias m7a --drop 0.7 --seed $sd 2>&1 | tail -1
done
nice -n 10 python src/stack.py $S --models hgb 2>&1 | tail -1
A="m7"; B="m7a"; for i in 1 2 3 4 5 6; do A="$A+m7s$i"; B="$B+m7as$i"; done
for cfg in "lda" "$A" "lda,$A" "lda,hgb,$A" "lda,hgb,$A,$B" "lda,lda-alt,hgb,$A,$B"; do
  echo "=== c438 | $cfg ==="
  nice -n 15 python src/blend.py --prep-tag $P --step 0.2 --nested --models "$cfg" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"
done
echo "C438_DONE"
