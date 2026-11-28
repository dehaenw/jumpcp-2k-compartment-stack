#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
for sd in 3 4 5 6; do nice -n 5 python src/stack.py --models mlp15-alt --seed $sd 2>&1 | tail -1; done
A="mlp15"; B="mlp15-alt"
for i in 1 2 3 4 5 6; do A="$A+mlp15s$i"; B="$B+mlp15-alts$i"; done
echo "=== seven seeds on both MLP members ==="
nice -n 15 python src/blend.py --step 0.2 --nested --models "lda,hgb,$A,$B" 2>&1 \
  | grep -E "per-subset|LOSO test-mix|nested share"
echo "=== and with rf once it exists ==="
echo "ALTSEEDS2_DONE"
