"""SILVER -> GOLD : aggregated tables used by the dashboard."""
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from common import get_spark, CURATED, GOLD

spark = get_spark("MedData-02-analytics")
df = spark.read.parquet(f"{CURATED}/images_metadata").cache()

# 1. Concept frequency (with readable name)
concept_freq = (df.select(F.explode("concepts").alias("c"))
                .select("c.cui", "c.name")
                .groupBy("cui", "name").count().orderBy(F.desc("count")))

# 2. Most frequent caption words
word_freq = (df.select(F.explode("keywords").alias("word"))
             .groupBy("word").count().orderBy(F.desc("count")).limit(500))

# 3. Statistics per split
split_stats = df.groupBy("split").agg(
    F.count("*").alias("n_images"),
    F.round(F.avg("word_count"), 2).alias("avg_words"),
    F.round(F.avg("n_concepts"), 2).alias("avg_concepts"),
    F.expr("percentile_approx(word_count, 0.5)").alias("median_words"),
    F.max("word_count").alias("max_words"))

# 4. Images per modality (+ average caption length)
modality_stats = df.groupBy("modality").agg(
    F.count("*").alias("n_images"), F.round(F.avg("word_count"), 2).alias("avg_words")
).orderBy(F.desc("n_images"))

# 5. Caption length distribution (bins of 5 words)
length_hist = (df.withColumn("bin", (F.floor(F.col("word_count") / 5) * 5))
               .groupBy("bin").count().orderBy("bin"))

# 6. Concept co-occurrence: self-join on image id, keep pairs c1 < c2 to avoid duplicates
pairs = df.select("image_id", F.explode("concepts").alias("c"))
a = pairs.select("image_id", F.col("c.cui").alias("cui1"), F.col("c.name").alias("name1"))
b = pairs.select("image_id", F.col("c.cui").alias("cui2"), F.col("c.name").alias("name2"))
cooc = (a.join(b, "image_id").filter(F.col("cui1") < F.col("cui2"))
        .groupBy("cui1", "name1", "cui2", "name2").count()
        .orderBy(F.desc("count")).limit(200))

# 7. Top 10 concepts for each modality (window function)
per_mod = (df.select("modality", F.explode("concepts").alias("c"))
           .select("modality", F.col("c.name").alias("name"))
           .groupBy("modality", "name").count())
w = Window.partitionBy("modality").orderBy(F.desc("count"))
modality_concepts = per_mod.withColumn("rank", F.row_number().over(w)).filter("rank <= 10")

for name, d in [("concept_freq", concept_freq), ("word_freq", word_freq),
                ("split_stats", split_stats), ("modality_stats", modality_stats),
                ("length_hist", length_hist), ("cooccurrence", cooc),
                ("modality_concepts", modality_concepts)]:
    d.coalesce(1).write.mode("overwrite").parquet(f"{GOLD}/{name}")   # small tables -> 1 file
    print(f"gold/{name}: written")
spark.stop()
