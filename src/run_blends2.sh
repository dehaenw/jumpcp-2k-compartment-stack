#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "BLENDS_DONE" logs/blends.log 2>/dev/null; do sleep 20; done
b() { echo "=== $* ==="; nice -n 15 python src/blend.py --step "$1" --nested --models "$2" 2>&1 \
        | grep -E "nested share|per-subset|LOSO test-mix|distinct"; }
# mlp15-alt is a poor target-route member (0.073 against 0.114) but the best
# control-route member on the two sources that have no target plates, so it is
# offered to both and the per-route search can take it or leave it
b 1.0 mlp15-alt
b 0.2 lda,hgb,mlp15+mlp15s1+mlp15s2,mlp15-alt
b 0.25 lda,lda-alt,hgb,mlp15+mlp15s1+mlp15s2,mlp15-alt
echo "BLENDS2_DONE"
