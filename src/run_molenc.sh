#!/bin/bash
# Consensus phenotypes under the honest split, contrastive pretraining of the
# molecule encoder at 115k compounds, then transfer into the TARGET specialist
# -- the one head that actually needs chemistry.
#
# Four transfer arms, so the pretrained weights are separated from the change of
# feature layout that comes with them:
#   baseline    209 RDKit descriptors, random init   (current best, 0.0573)
#   layout      ECFP + descriptors, random init      (the control)
#   pretrained  ECFP + descriptors, pretrained init
#   frozen      ECFP + descriptors, pretrained and frozen
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
until grep -q "DOWNLOAD DONE" logs/cpg0016_download.log; do sleep 20; done
echo "=== [1/3] consensus phenotypes ==="
python src/profiles.py 2>&1
echo "=== [2/3] contrastive pretraining ==="
python src/pretrain_molenc.py --epochs 60 2>&1

CK=data/molenc_pretrained.pt
echo "=== [3/3] transfer into the TARGET specialist ==="
arm () {
  nm="$1"; shift
  echo "--- specialist, molenc=$nm ---"
  python src/train_molhead.py --mode structural --plates target --select target \
      --class-weight none --save-scores --epochs 60 --tag "_spec_tr_$nm" "$@" 2>&1
}
arm baseline   --no-ecfp --no-moa
arm layout     --molenc-init "$CK" --molenc-layout-only
arm pretrained --molenc-init "$CK"
arm frozen     --molenc-init "$CK" --freeze-molenc
echo "=== MOLENC DONE ==="
