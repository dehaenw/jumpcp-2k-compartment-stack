#!/bin/bash
# The assembled well-level COMPOUND profiles for all of JUMP (115,795 compounds).
# Public bucket, no credentials. Resumable: -C - picks up a partial file.
set -u
cd $PWD/data/raw/cpg0016
BASE=https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_all/workspace
curl -L -C - --retry 10 --retry-delay 5 -o profiles.parquet \
     "$BASE/profiles_assembled/COMPOUND/v1.0/profiles.parquet"
echo "=== DOWNLOAD DONE ==="
ls -la profiles.parquet
