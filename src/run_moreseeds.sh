#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
S="--feats data/feat_c438_avg.npz --prep-tag _c438"
for sd in 7 8 9 10 11; do
  for spec in "mlp15 m7 0.7" "mlp15-alt m7a 0.7" "mlp15 m3 0.3" "mlp15-alt m3a 0.3"; do
    set -- $spec
    nice -n 5 python src/stack.py $S --models "$1" --alias "$2" --drop "$3" --seed $sd 2>&1 | tail -1
  done
done
j() { b=$1; k=$2; o="$b"; for i in $(seq 1 $((k-1))); do o="$o+${b}s$i"; done; echo "$o"; }
for k in 7 9 12; do
  A=$(j m7 $k); B=$(j m7a $k); C=$(j m3 $k); D=$(j m3a $k)
  echo "=== $k seeds, nested over all six members ==="
  nice -n 15 python src/blend.py --prep-tag _c438 --step 0.25 --nested \
    --models "lda,hgb,$A,$B,$C,$D" 2>&1 | grep -E "per-subset|LOSO test-mix"
done
echo "MORESEEDS_DONE"
