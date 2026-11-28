#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
# the 119 GB extraction pass evicts the tile cache from RAM; one sequential read
# puts it back, after which the CNN's random access is served from memory
while ! grep -q "FEATS438_DONE" logs/feats438.log 2>/dev/null; do sleep 30; done
echo "extraction finished, warming the tile cache"
dd if=data/img250_tiles.npy of=/dev/null bs=16M 2>&1 | tail -1
python src/stack_cnn.py --name cnn --epochs-control 10 --epochs-target 16 --workers 8 2>&1
