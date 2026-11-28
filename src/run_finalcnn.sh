#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f env/project.env ] && source env/project.env
# the submission's member, fitted on all nine public sources
python src/train_final_cnn.py 2>&1
# the same fit without source 2, so src/verify_cnn.py has a fold to check against
python src/train_final_cnn.py --exclude source_2 2>&1
echo RUNFINALCNN_DONE
