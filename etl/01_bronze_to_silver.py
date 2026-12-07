"""BRONZE -> SILVER : read raw CSV, clean, enrich, write partitioned Parquet.

Steps: extract -> data-quality metrics -> clean -> text features -> concept
names join -> modality detection -> load (Parquet partitioned by split).
"""
import json
from pyspark.sql import functions as F
from pyspark.errors import AnalysisException
from common import get_spark, RAW, CURATED, SPLITS, REPORTS

spark = get_spark("MedData-01-bronze-to-silver")

# Small stop-word list + radiology "filler" words that carry no information.
STOP = ["the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "with", "without", "for",
        "by", "from", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those",
        "as", "its", "it", "his", "her", "their", "there", "which", "who", "after", "before",
        "shows", "showing", "showed", "image", "images", "patient", "arrow", "arrows", "figure",
        "fig", "demonstrates", "demonstrating", "revealing", "revealed", "view", "scan"]


# ------------------------------------------------------------------ EXTRACT
def read_split(split: str):
    captions = (spark.read.option("header", True)
                .option("multiLine", True).option("escape", '"')      # captions may contain commas/newlines
                .csv(f"{RAW}/metadata/{split}_captions.csv"))
    concepts = spark.read.option("header", True).csv(f"{RAW}/metadata/{split}_concepts.csv")
    return captions.join(concepts, "ID", "left").withColumn("split", F.lit(split))


raw = None
for s in SPLITS:
    part = read_split(s)
    raw = part if raw is None else raw.unionByName(part)
raw = raw.cache()

# --------------------------------------------------------- DATA QUALITY (before)
n_raw = raw.count()
n_unique = raw.select("ID").distinct().count()
dq = {
    "rows_raw": n_raw,
    "duplicate_ids": n_raw - n_unique,
    "null_caption": raw.filter(F.col("Caption").isNull()).count(),
    "short_caption_le5": raw.filter(F.length(F.trim("Caption")) <= 5).count(),
    "null_cuis": raw.filter(F.col("CUIs").isNull() | (F.trim("CUIs") == "")).count(),
}

# ---------------------------------------------------------------- TRANSFORM
# NB: Spark column names are case-insensitive -> rename raw "CUIs" so it cannot clash with "cuis"
df = (raw.withColumnRenamed("CUIs", "cuis_raw").dropDuplicates(["ID"])
      .filter(F.col("Caption").isNotNull() & (F.length(F.trim("Caption")) > 5)))

lower = F.lower(F.col("Caption"))
clean = F.trim(F.regexp_replace(F.regexp_replace(lower, r"[^a-z0-9\s\-]", " "), r"\s+", " "))

df = (df.withColumn("caption_clean", clean)
        .withColumn("word_count", F.size(F.split("caption_clean", " ")))
        .withColumn("caption_length", F.length("caption_clean"))
        .withColumn("keywords", F.array_distinct(F.filter(
            F.split("caption_clean", " "),
            lambda w: (F.length(w) > 2) & (~w.isin(STOP)))))
        # CUIs: "C001;C002" -> ["C001","C002"] (robust to null / empty / spaces)
        .withColumn("cuis", F.filter(
            F.split(F.coalesce(F.trim("cuis_raw"), F.lit("")), r"\s*;\s*"),
            lambda c: F.length(c) > 0))
        .withColumn("n_concepts", F.size("cuis"))
        # Imaging modality guessed from the caption text (order matters: PET/CT -> PET)
        .withColumn("modality",
            F.when(lower.rlike(r"\bpet\b|positron"), "PET")
             .when(lower.rlike(r"\bct\b|computed tomograph|\bcect\b"), "CT")
             .when(lower.rlike(r"\bmri?\b|magnetic resonance|\bflair\b|\bt[12]-?weighted"), "MRI")
             .when(lower.rlike(r"x-?ray|radiograph|roentgen"), "X-ray")
             .when(lower.rlike(r"ultraso|sonograph|doppler|echocardio"), "Ultrasound")
             .when(lower.rlike(r"angiogra|\bdsa\b"), "Angiography")
             .otherwise("Unknown"))
        .withColumn("image_relpath",
            F.concat(F.lit("images/"), F.col("split"), F.lit("/"), F.col("ID"), F.lit(".jpg"))))

# -------------------------------------------- JOIN CUI -> human readable name
exploded = df.select("ID", F.explode_outer("cuis").alias("cui")).filter(F.col("cui").isNotNull())
try:
    cui_raw = spark.read.option("header", True).csv(f"{RAW}/metadata/cui_names.csv")
    low = {c.lower(): c for c in cui_raw.columns}           # tolerate CUI/cui/concept, Name/name/...
    c_cui = low.get("cui") or low.get("concept") or cui_raw.columns[0]
    c_name = low.get("name") or low.get("concept_name") or cui_raw.columns[1]
    cui_dict = cui_raw.select(F.col(c_cui).alias("d_cui"), F.col(c_name).alias("d_name"))
    named = exploded.join(F.broadcast(cui_dict), exploded.cui == cui_dict.d_cui, "left")
    dq["unknown_cuis_rows"] = named.filter(F.col("d_name").isNull()).count()
    if dq["unknown_cuis_rows"] == exploded.count():
        print("WARN: no CUI matched the dictionary -> check column names / CUI format in cui_names.csv")
    concepts = (named.groupBy("ID").agg(F.collect_list(
        F.struct(F.col("cui"), F.coalesce("d_name", F.col("cui")).alias("name"))).alias("concepts")))
except AnalysisException:
    print("WARN: cui_names.csv not found -> concept names fall back to CUI codes")
    dq["unknown_cuis_rows"] = None
    concepts = (exploded.groupBy("ID").agg(F.collect_list(
        F.struct("cui", F.col("cui").alias("name"))).alias("concepts")))

df = (df.join(concepts, "ID", "left")
        .withColumn("concepts", F.coalesce("concepts", F.array().cast("array<struct<cui:string,name:string>>")))
        .withColumnRenamed("ID", "image_id")
        .withColumnRenamed("Caption", "caption")
        .drop("cuis_raw"))

dq["rows_clean"] = df.count()
dq["rows_dropped"] = dq["rows_raw"] - dq["rows_clean"]

# --------------------------------------------------------------------- LOAD
(df.write.mode("overwrite").partitionBy("split").parquet(f"{CURATED}/images_metadata"))

REPORTS.mkdir(parents=True, exist_ok=True)
(REPORTS / "dq_report.json").write_text(json.dumps(dq, indent=2))
print("DATA QUALITY REPORT:", json.dumps(dq, indent=2))
spark.stop()
