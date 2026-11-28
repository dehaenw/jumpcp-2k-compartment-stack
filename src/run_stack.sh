#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
python src/stack.py --models hgb 2>&1
python src/stack.py --models mlp 2>&1
echo "STACK_STAGE1_DONE"
