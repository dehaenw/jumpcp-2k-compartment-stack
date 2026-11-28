#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
while ! grep -q "FEATS438_DONE" logs/feats438.log 2>/dev/null; do sleep 30; done
nice -n 10 python src/stack.py --models rf 2>&1
echo "RF_DONE"
