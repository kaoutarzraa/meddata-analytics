"""Shared configuration and helpers for all Spark jobs."""
import os
from pathlib import Path
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
# BASE is the root of the data lake. Same sub-folders locally and on HDFS:
#   <BASE>/raw       bronze  (images + CSV as downloaded)
#   <BASE>/curated   silver  (clean Parquet)
#   <BASE>/gold      gold    (aggregated Parquet)
BASE = os.getenv("MEDDATA_BASE", f"file://{ROOT / 'data'}").rstrip("/")
RAW, CURATED, GOLD = f"{BASE}/raw", f"{BASE}/curated", f"{BASE}/gold"
SPLITS = ["train", "valid", "test"]
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "meddata")
REPORTS = Path(os.getenv("MEDDATA_REPORTS", str(ROOT / "reports")))


def get_spark(app_name: str) -> SparkSession:
    spark = (SparkSession.builder.appName(app_name)
             .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "8"))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark
