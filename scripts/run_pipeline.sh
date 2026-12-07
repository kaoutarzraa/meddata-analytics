#!/usr/bin/env bash
# Run the complete pipeline.  Usage:
#   ./scripts/run_pipeline.sh local     # Spark local mode on ./data  (no Hadoop needed)
#   ./scripts/run_pipeline.sh hdfs      # spark-submit against HDFS   (needs a running cluster)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-local}"
export PYTHONPATH="$PWD/etl:${PYTHONPATH:-}"

if [ "$MODE" = "local" ]; then
  export MEDDATA_BASE="${MEDDATA_BASE:-file://$PWD/data}"
  [ -d data/raw/metadata ] || python scripts/generate_sample_data.py --n 900 --out data
  RUN="python"
else
  export MEDDATA_BASE="${MEDDATA_BASE:-hdfs://namenode:9000/meddata}"
  RUN="${SPARK_SUBMIT:-/opt/spark/bin/spark-submit}"
fi

echo "== MODE=$MODE  BASE=$MEDDATA_BASE"
for step in 01_bronze_to_silver 02_analytics 03_load_mongo 04_benchmark; do
  echo "---- $step"; $RUN etl/$step.py
done
echo "Pipeline finished. Start the dashboard:  streamlit run app/dashboard.py"
