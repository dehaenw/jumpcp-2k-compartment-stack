#!/usr/bin/env bash
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE=jumpcp-submission:latest
BUNDLE=${1:-models/final_bundle_no_source_2.joblib}
docker build -t $IMAGE . 2>&1 | tail -3
# the honest run mounts the bundle that never saw the fixture's source over the
# one baked into the image
docker run --rm \
  -v $PWD/data/container_fixture:/fixture:ro \
  -v $PWD/$BUNDLE:/submission/models/final_bundle.joblib:ro \
  -v $PWD/src/container_test.py:/submission/container_test.py:ro \
  -e OMP_NUM_THREADS=16 \
  $IMAGE python /submission/container_test.py 2>&1
