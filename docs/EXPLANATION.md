# MedData Analytics - design notes

## 1. Why this architecture (medallion)
| Layer | Location | Format | Why |
|---|---|---|---|
| Bronze / raw | HDFS `/meddata/raw` | images + CSV as-is | Immutable source of truth, can always replay the pipeline |
| Silver / curated | HDFS `/meddata/curated` | Parquet, partitioned by `split` | Clean, typed, columnar → fast Spark reads; partition pruning when filtering by split |
| Gold | HDFS `/meddata/gold` | small Parquet tables | Pre-aggregated answers; cheap to serve |
| Serving | MongoDB | documents + indexes | Low-latency search for the dashboard |

**HDFS vs MongoDB:** HDFS is optimised for big sequential scans, bad at random lookups. MongoDB is the opposite.
So Spark does the heavy batch work on HDFS and MongoDB serves interactive queries. Images stay on HDFS; Mongo only stores
`image_relpath` (never blobs → database stays small).

## 2. HDFS concepts to know
- **NameNode** = metadata (file→blocks map). **DataNodes** = the blocks (128 MB default). **Replication** (here 2, prod 3) = fault tolerance.
- **Small-files problem:** ROCOv2 has ~80k small JPEGs; every file costs NameNode memory and a Spark task. Mitigation: pack
  images (HAR, SequenceFile, or Parquet with binary column). Our design keeps images raw because they are only *served*,
  not processed by Spark - Spark processes the *metadata* (a few big CSV/Parquet files).
- `hdfs fsck <path> -files -blocks -locations` shows the block layout.

## 3. ETL decisions (01_bronze_to_silver.py)
| Step | Why |
|---|---|
| `multiLine` + `escape='"'` when reading captions | Captions contain commas and newlines; default CSV parsing would break rows |
| Data-quality metrics *before* cleaning | You can prove what was wrong (dups, nulls, short text, unknown CUIs) |
| `dropDuplicates(["ID"])`, drop null/short captions | Key integrity + remove noise |
| lowercase, strip punctuation, collapse spaces | Normalised text for search/statistics; original caption kept too |
| keywords = tokens > 2 chars, minus stop-words (incl. domain fillers like "shows", "patient") | Meaningful word frequencies |
| CUI string → array, `explode` + **broadcast join** with name dictionary → `collect_list(struct)` | Dictionary is small → broadcast avoids a shuffle |
| Modality via regex on caption (PET before CT) | Cheap enrichment enabling per-modality analysis. Heuristic → documented as a limitation |
| `partitionBy("split")` | Partition pruning |
**Pitfall worth knowing:** Spark column names are case-insensitive, so `drop("CUIs")` also dropped the new `cuis`
column. Fixed by renaming the raw column to `cuis_raw`.

## 4. Analytics (02_analytics.py)
Frequency = `explode` + `groupBy` + `count`. Co-occurrence = self-join on image id with `cui1 < cui2` (each pair counted once,
no self-pairs). Top-N per modality = `row_number()` window function. Small outputs use `coalesce(1)` (one file).

## 5. MongoDB (03_load_mongo.py)
- One document per image, concepts embedded (array of `{cui,name}`) - natural for a variable-length list, no joins.
- `foreachPartition` + `bulk_write(ReplaceOne(upsert=True))` → each executor writes in parallel; re-running is **idempotent**.
- Indexes: text on `caption` (full-text search), `concepts.cui` (filter by concept), `keywords`, `(split, modality)` compound.
- Only one text index per collection is allowed in MongoDB.

## 6. Benchmarks (`etl/04_benchmark.py`)
Parquet vs CSV, effect of `spark.sql.shuffle.partitions`, Mongo `COLLSCAN` vs `IXSCAN`. Results are only meaningful on the full dataset (~80k rows) or a larger synthetic set (`--n 200000`); on tiny samples the differences are noise.

## 7. Design FAQ
1. *Why Parquet?* Columnar + compressed + schema + predicate/projection pushdown.
2. *Why not store images in MongoDB?* 16 MB doc limit, bloat; GridFS possible but HDFS already holds them.
3. *Why both HDFS and MongoDB?* Batch analytics vs low-latency serving (see §1).
4. *What if a DataNode dies?* Blocks are replicated; NameNode re-replicates.
5. *How does it scale?* Add DataNodes/Spark executors; ETL is stateless and partitioned; Mongo can be sharded.
6. *Limitations?* Modality is regex-based (could be an image classifier); CUI names need the dictionary; single-node Mongo;
   no streaming/orchestration (Airflow would be the next step).
7. *Spark lazy evaluation?* Transformations build a DAG; actions (`count`, `write`) trigger execution - that is why we `cache()` reused DataFrames.
