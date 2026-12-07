#!/usr/bin/env bash
# Upload the raw zone (images + CSV) from ./data/raw to HDFS.
# Run inside the namenode container:  docker compose exec namenode bash /project/scripts/ingest_hdfs.sh
set -euo pipefail
SRC="${1:-/project/data/raw}"
DST="${2:-/meddata/raw}"
hdfs dfs -mkdir -p "$DST/metadata" "$DST/images" /meddata/curated /meddata/gold
hdfs dfs -put -f "$SRC/metadata/"* "$DST/metadata/"
for split in train valid test; do
  hdfs dfs -mkdir -p "$DST/images/$split"
  hdfs dfs -put -f "$SRC/images/$split/"* "$DST/images/$split/"
done
hdfs dfs -ls -h /meddata/raw
hdfs dfs -du -h /meddata
echo "--- block layout / replication (useful to illustrate HDFS replication):"
hdfs fsck /meddata/raw/metadata -files -blocks -locations | head -30
