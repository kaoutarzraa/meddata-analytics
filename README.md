# 🩻 MedData Analytics

**An end-to-end Big Data pipeline for radiology image–caption data (ROCOv2).**
HDFS (storage) → PySpark (ETL + analytics) → MongoDB (serving) → Streamlit (interactive dashboard).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Spark](https://img.shields.io/badge/PySpark-3.5-orange) ![MongoDB](https://img.shields.io/badge/MongoDB-7-green) ![Docker](https://img.shields.io/badge/Docker-compose-informational)

<!-- Add 1-2 screenshots of the dashboard here:  ![Dashboard](docs/dashboard.png) -->

## Why this project
Medical imaging datasets pair thousands of images with free-text captions and standardized medical concepts (UMLS CUIs).
This project turns the raw files of **ROCOv2 (~80k radiology images)** into a clean, queryable analytics platform:
data-quality checks, text processing, concept statistics, and a searchable dashboard.

## Architecture (medallion)
```
raw (bronze)           curated (silver)              gold                     serving
images + CSV   ──►   clean Parquet, by split  ──►  aggregated Parquet  ──►  MongoDB  ──►  Streamlit
(HDFS)               (HDFS)                        (HDFS)                   documents + indexes
        01_bronze_to_silver.py        02_analytics.py          03_load_mongo.py
```
- **Bronze → Silver**: CSV parsing (multi-line captions), data-quality report, deduplication, text cleaning, tokenization with stop-words, CUI parsing, concept-name join (broadcast), imaging-modality detection (regex heuristic), Parquet partitioned by `split`.
- **Silver → Gold**: 7 aggregated tables (concept & word frequency, split and modality statistics, caption-length histogram, concept co-occurrence, top concepts per modality).
- **Serving**: one MongoDB document per image (idempotent upsert) + precomputed stat collections + indexes (text, concept, keywords, compound).
- **Dashboard**: 5 tabs, MongoDB backend with automatic Parquet fallback.

## Results on ROCOv2
| Metric | Value |
|---|---|
| Raw rows → clean rows | 80,080 → 80,070 (10 dropped: captions too short) |
| Split sizes (train / valid / test) | 60,153 / 9,945 / 9,972 |
| Avg. caption length | ~21 words, ~3.4 concepts per image |
| Most frequent modalities | CT (23.2k), X-ray (14.0k), MRI (9.6k), Ultrasound (7.4k) |

Modality is inferred from caption text with regular expressions; ~28% of images stay `Unknown`. A trained image classifier would be the natural improvement.

## Tech stack
PySpark · HDFS (Hadoop 3) · MongoDB · Parquet · Streamlit · Plotly · Docker Compose · pytest

## Project structure
| Path | Role |
|---|---|
| `etl/01_bronze_to_silver.py` | Cleaning, enrichment, data-quality report → silver Parquet |
| `etl/02_analytics.py` | 7 gold tables |
| `etl/03_load_mongo.py` | Idempotent load into MongoDB + indexes |
| `etl/04_benchmark.py` | CSV vs Parquet, shuffle partitions, Mongo with/without index |
| `app/dashboard.py` | Full Streamlit dashboard |
| `app/dashboard_simple.py` | Simplified version: a single free-text search bar |
| `scripts/` | Sample-data generator, ROCOv2 downloader, HDFS ingestion, pipeline runner |
| `docker-compose.yml` | HDFS (1 NameNode + 2 DataNodes), MongoDB, Spark runner |
| `tests/` | End-to-end pytest on a tiny synthetic dataset |
| `docs/EXPLANATION.md` | Design decisions and trade-offs |

## Quick start A - local mode (no Hadoop needed)
Requires Python 3.10+ and Java 11/17/21.
```bash
git clone https://github.com/<your-username>/meddata-analytics.git
cd meddata-analytics
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
./scripts/run_pipeline.sh local        # generates synthetic data if none is found, then runs the ETL
streamlit run app/dashboard.py         # works from Parquet even without MongoDB
```
For MongoDB in local mode: `docker run -d -p 27017:27017 mongo:7`, or run with `MONGO_URI=mock` to skip it.

## Quick start B - cluster mode (HDFS + MongoDB + Spark in Docker)
```bash
docker compose up -d                                   # HDFS UI: http://localhost:9870
python scripts/generate_sample_data.py --n 5000        # or scripts/download_rocov2.py for real data
docker compose exec namenode bash /project/scripts/ingest_hdfs.sh
docker compose exec spark bash /project/scripts/run_pipeline.sh hdfs
docker compose exec namenode bash /project/scripts/cache_images.sh 300
LOCAL_DATA_DIR=./data streamlit run app/dashboard.py
```

## Using the real ROCOv2 dataset
```bash
python scripts/download_rocov2.py --out data --limit 5000    # needs internet; omit --limit for the full set
```
Place the CUI → concept-name dictionary at `data/raw/metadata/cui_names.csv` (a `CUI` column and a `Name` column; common variants are auto-detected). Without it, concept names fall back to the raw CUI codes.

Copy `.env.example` to `.env` to change paths or the MongoDB URI.

## Tests
```bash
pytest -q        # runs the ETL on a tiny synthetic dataset (~1 min)
```

## Limitations & next steps
- Modality detection is regex-based (see above).
- Single-node MongoDB; no orchestration (Airflow would be the next step) and no streaming.
- Docker cluster mode targets local development, not production (HDFS permissions are disabled in `hadoop.env`).

## Data & license
The dataset is **not** included in this repository. ROCOv2 is published by Rückert et al. (2024, *Scientific Data*); check its license before reusing the data. The bundled sample generator produces **synthetic** data only, whose statistics must not be presented as ROCOv2 results.

Code released under the MIT License (see `LICENSE`).

## Author
**Kaoutar Zraa** — Master's student in Artificial Intelligence & Cybersecurity, Ibn Tofail University (Kénitra)
[LinkedIn](https://www.linkedin.com/in/<your-profile>) · [GitHub](https://github.com/<your-username>)
