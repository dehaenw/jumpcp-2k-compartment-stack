#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
while ! grep -q "MLP2_DONE" logs/mlp2.log 2>/dev/null; do sleep 20; done
nice -n 5 python src/stack.py --models mlp15-alt 2>&1
echo "MLP3_DONE"
