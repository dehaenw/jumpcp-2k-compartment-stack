#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
export OMP_NUM_THREADS=2
for m in mlp15 mlp30; do nice -n 5 python src/stack.py --models $m 2>&1; done
# three seeds of the better schedule are averaged with equal weight, which needs
# no tuning and is the one ensemble that cannot be an artefact of selection
for sd in 1 2; do nice -n 5 python src/stack.py --models mlp15 --seed $sd 2>&1; done
echo "MLP2_DONE"
