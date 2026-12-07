"""Benchmarks to include in the report: CSV vs Parquet, Mongo with/without index."""
import json, time
from pyspark.sql import functions as F
from common import get_spark, RAW, CURATED, REPORTS, MONGO_URI, MONGO_DB

spark = get_spark("MedData-04-benchmark")
res = {}


def timed(fn, repeat=3):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return round(best, 4)


# --- CSV (raw) vs Parquet (curated): same aggregation (images per split) ---
csv_df = (spark.read.option("header", True).option("multiLine", True).option("escape", '"')
          .csv(f"{RAW}/metadata/*_captions.csv"))
pq_df = spark.read.parquet(f"{CURATED}/images_metadata")
res["csv_count_distinct_ids_s"] = timed(lambda: csv_df.select("ID").distinct().count())
res["parquet_count_distinct_ids_s"] = timed(lambda: pq_df.select("image_id").distinct().count())
res["csv_avg_caption_len_s"] = timed(lambda: csv_df.agg(F.avg(F.length("Caption"))).collect())
res["parquet_avg_caption_len_s"] = timed(lambda: pq_df.agg(F.avg("caption_length")).collect())

# --- shuffle partitions sensitivity ---
for p in (1, 4, 16):
    spark.conf.set("spark.sql.shuffle.partitions", str(p))
    res[f"groupby_concepts_shuffle{p}_s"] = timed(
        lambda: pq_df.select(F.explode("concepts.cui").alias("c")).groupBy("c").count().collect())

# --- MongoDB: query with vs without index (needs a real server) ---
try:
    from pymongo import MongoClient
    coll = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)[MONGO_DB].images
    coll.estimated_document_count()
    q = {"concepts.cui": "C0040405"}
    coll.drop_index("concept_cui")
    res["mongo_filter_no_index_s"] = timed(lambda: list(coll.find(q)))
    res["mongo_explain_no_index"] = coll.find(q).explain()["queryPlanner"]["winningPlan"]["stage"] \
        if "stage" in coll.find(q).explain()["queryPlanner"]["winningPlan"] else "COLLSCAN"
    coll.create_index("concepts.cui", name="concept_cui")
    res["mongo_filter_with_index_s"] = timed(lambda: list(coll.find(q)))
except Exception as e:
    res["mongo"] = f"skipped ({type(e).__name__}: MongoDB not reachable)"

REPORTS.mkdir(parents=True, exist_ok=True)
(REPORTS / "benchmark.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=2, default=str))
spark.stop()
