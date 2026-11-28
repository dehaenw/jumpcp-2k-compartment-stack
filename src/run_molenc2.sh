#!/bin/bash
# The 60-epoch pretraining peaked at epoch 10, which on a one-cycle schedule is
# mid-ramp at high LR. Re-run with a schedule that actually ends there, then
# transfer the better encoder.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "MOLENC DONE" logs/molenc.log; do sleep 15; done
echo "=== short-schedule pretraining ==="
python src/pretrain_molenc.py --epochs 12 --tag _short 2>&1
CK=data/molenc_pretrained_short.pt
for v in "pretrained:" "frozen:--freeze-molenc"; do
  nm="${v%%:*}"; extra="${v#*:}"
  echo "--- specialist, molenc=${nm}-short ---"
  python src/train_molhead.py --mode structural --plates target --select target \
      --class-weight none --save-scores --epochs 60 --molenc-init "$CK" $extra \
      --tag "_spec_tr_${nm}_short" 2>&1
done
echo "=== MOLENC2 DONE ==="
