#!/usr/bin/env bash
# Copy a sample of images from HDFS to the local disk so the dashboard can display them.
# Usage: docker compose exec namenode bash /project/scripts/cache_images.sh [N_PER_SPLIT]
set -euo pipefail
N="${1:-300}"
for split in train valid test; do
  mkdir -p "/project/data/raw/images/$split"
  hdfs dfs -ls "/meddata/raw/images/$split" | awk 'NR>1{print $NF}' | head -n "$N" | \
    xargs -I{} hdfs dfs -get -f {} "/project/data/raw/images/$split/"
done
