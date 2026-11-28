#!/bin/bash
# Leave-one-source-out on the existing 200px features: an honest internal number
# for what we already have, plus a re-test of the two normalisation choices that
# were rejected earlier without a regulariser.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
F=data/features_train.npz
for cfg in "center:none:poscon8" "rz:none:poscon8" "rz-reg:none:poscon8" \
           "rz-reg:source:poscon8" "rz-reg:source-layout:poscon8" \
           "rz-reg:source-layout:none"; do
  n="${cfg%%:*}"; r="${cfg#*:}"; w="${r%%:*}"; ro="${r##*:}"
  echo "=== norm=$n whiten=$w route=$ro ==="
  python src/loso.py --feats "$F" --norm "$n" --whiten "$w" --route "$ro" --tag _200 2>&1
done
echo "=== LOSO200 DONE ==="
