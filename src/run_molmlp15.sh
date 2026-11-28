#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "MLP3_DONE" logs/mlp3.log 2>/dev/null; do sleep 20; done
# the free-head MLP is better at 15 epochs than at 80, so the molecule-conditioned
# head has to be compared at 15 too before calling the molecular side closed
nice -n 5 python src/stack.py --models molmlp15 2>&1
echo "MOLMLP15_DONE"
