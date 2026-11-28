#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
while ! grep -q "STACK_STAGE1_DONE" logs/stack1.log 2>/dev/null; do sleep 30; done
python src/stack.py --models molmlp 2>&1
echo "MOLMLP_DONE"
