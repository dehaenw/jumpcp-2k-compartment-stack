#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=3
while ! grep -q "C438_DONE" logs/c438.log 2>/dev/null; do sleep 30; done
S="--feats data/feat_c438_avg.npz --prep-tag _c438"
# dropout 0.3 is a worse single model than 0.7 (0.2806 against 0.2887) but a better
# stack member, because two dropout levels are more diverse than seven seeds of one
for sd in 0 1 2 3 4 5 6; do
  nice -n 5 python src/stack.py $S --models mlp15 --alias m3 --drop 0.3 --seed $sd 2>&1 | tail -1
  nice -n 5 python src/stack.py $S --models mlp15-alt --alias m3a --drop 0.3 --seed $sd 2>&1 | tail -1
done
A="m7"; B="m7a"; C="m3"; D="m3a"
for i in 1 2 3 4 5 6; do A="$A+m7s$i"; B="$B+m7as$i"; C="$C+m3s$i"; D="$D+m3as$i"; done
for cfg in "lda,hgb,$C,$D" "lda,hgb,$A,$B,$C" "lda,hgb,$A,$B,$C,$D"; do
  echo "=== c438 | $cfg ==="
  nice -n 15 python src/blend.py --prep-tag _c438 --step 0.25 --nested --models "$cfg" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"
done
echo "C438B_DONE"
