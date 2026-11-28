#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
b() { echo "=== $* ==="; nice -n 15 python src/blend.py --step "$1" --nested --models "$2" 2>&1 \
        | grep -E "cached models|nested share|per-subset|LOSO test-mix|share=.*lda|distinct"; }
b 1.0  mlp15
b 1.0  mlp15+mlp15s1+mlp15s2
b 0.1  lda,mlp15
b 0.1  lda,mlp15+mlp15s1+mlp15s2
b 0.2  lda,hgb,mlp15+mlp15s1+mlp15s2
b 0.2  lda,hgb,mlp15+mlp15s1+mlp15s2,molmlp
echo "BLENDS_DONE"
