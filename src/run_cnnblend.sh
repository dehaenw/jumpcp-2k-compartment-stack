#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
# the CNN reads pixels, so its cached predictions are the same whichever feature
# file the other members used; the copies under the _c438 suffix are the same files
j() { b=$1; k=$2; o="$b"; for i in $(seq 1 $((k-1))); do o="$o+${b}s$i"; done; echo "$o"; }
A=$(j m7 7); B=$(j m7a 7); C=$(j m3 7); D=$(j m3a 7)
echo "=== cnn alone ==="
nice -n 15 python src/blend.py --prep-tag _c438 --step 1.0 --nested --models "cnn" 2>&1 \
  | grep -E "per-subset|LOSO test-mix|nested share"
for cfg in "lda,hgb,$A,$B,$C,$D" "lda,hgb,$A,$B,$C,$D,cnn" "lda,hgb,$B,$D,cnn" "lda,hgb,$A,$B,$C,cnn"; do
  echo "=== $cfg ==="
  nice -n 15 python src/blend.py --prep-tag _c438 --step 0.25 --nested --models "$cfg" 2>&1 \
    | grep -E "per-subset|LOSO test-mix"
done
echo "CNNBLEND_DONE"
