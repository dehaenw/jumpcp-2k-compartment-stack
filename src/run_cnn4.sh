#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
while ! grep -qE "RUNCNNSUB2_DONE" logs/cnnsub3.log 2>/dev/null; do sleep 20; done
echo "=== refit all nine control folds, predict with four quadrants ==="
python src/stack_cnn4.py 2>&1

export OMP_NUM_THREADS=8
j() { b=$1; k=$2; o="$b"; for i in $(seq 1 $((k-1))); do o="$o+${b}s$i"; done; echo "$o"; }
A=$(j m7 7); B=$(j m7a 7); C=$(j m3 7); D=$(j m3a 7)
echo "=== the submitted blend, single-quadrant CNN (what 0.3304 was) ==="
python src/per_source.py --control "lda,hgb,$B,$D,cnn" --target "$A,$B,$C" \
  --suffix sh0.05_c438 2>&1 | grep -E "^source|^mean|4 worst|^7 sources"
echo "=== the submitted blend, four-quadrant CNN (what the container runs) ==="
python src/per_source.py --control "lda,hgb,$B,$D,cnn4" --target "$A,$B,$C" \
  --suffix sh0.05_c438 2>&1 | grep -E "^source|^mean|4 worst|^7 sources"
echo "=== cnn4 alone, and the nested check ==="
python src/blend.py --prep-tag _c438 --step 1.0 --nested --models "cnn4" 2>&1 \
  | grep -E "per-subset|LOSO test-mix"
python src/blend.py --prep-tag _c438 --step 0.25 --nested \
  --models "lda,hgb,$B,$D,cnn4" 2>&1 | grep -E "per-subset|LOSO test-mix"
echo RUNCNN4_DONE
