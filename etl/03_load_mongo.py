"""SILVER/GOLD -> MongoDB.

* `images`  : one document per image (idempotent upsert, so re-runs are safe)
* others    : small precomputed stat collections for the dashboard
Set MONGO_URI=mock to use an in-memory mongomock (testing without a server).
"""
import json
from common import get_spark, CURATED, GOLD, MONGO_URI, MONGO_DB, REPORTS

BATCH = 1000
IMG_COLS = ["image_id", "split", "caption", "caption_clean", "keywords", "concepts", "cuis",
            "word_count", "n_concepts", "modality", "image_relpath"]
GOLD_TABLES = ["concept_freq", "word_freq", "split_stats", "modality_stats",
               "length_hist", "cooccurrence", "modality_concepts"]


def _to_doc(row):
    d = row.asDict(recursive=True)
    d["_id"] = d.pop("image_id")
    return d


def _write_partition(rows, uri, db, coll):       # runs on the executors
    from pymongo import MongoClient, ReplaceOne
    c, ops = MongoClient(uri)[db][coll], []
    for r in rows:
        d = _to_doc(r)
        ops.append(ReplaceOne({"_id": d["_id"]}, d, upsert=True))
        if len(ops) >= BATCH:
            c.bulk_write(ops, ordered=False); ops = []
    if ops:
        c.bulk_write(ops, ordered=False)


def get_db():
    if MONGO_URI == "mock":
        import mongomock
        return mongomock.MongoClient()[MONGO_DB]
    from pymongo import MongoClient
    return MongoClient(MONGO_URI)[MONGO_DB]


def create_indexes(db):
    from pymongo import TEXT
    if MONGO_URI != "mock":                       # mongomock has no text index
        db.images.create_index([("caption", TEXT)], name="caption_text")
    db.images.create_index("concepts.cui", name="concept_cui")
    db.images.create_index("keywords", name="keywords")
    db.images.create_index([("split", 1), ("modality", 1)], name="split_modality")


def main(spark=None, db=None):
    spark = spark or get_spark("MedData-03-load-mongo")
    db = db if db is not None else get_db()
    silver = spark.read.parquet(f"{CURATED}/images_metadata").select(*IMG_COLS)

    if MONGO_URI == "mock":          # executors would get separate in-memory DBs -> insert on driver
        for r in silver.toLocalIterator():
            d = _to_doc(r); db.images.replace_one({"_id": d["_id"]}, d, upsert=True)
    else:
        uri, dbn = MONGO_URI, MONGO_DB
        silver.foreachPartition(lambda rows: _write_partition(rows, uri, dbn, "images"))
    print("images loaded:", db.images.count_documents({}))

    for name in GOLD_TABLES:
        docs = [r.asDict(recursive=True) for r in spark.read.parquet(f"{GOLD}/{name}").collect()]
        db[name].drop()
        if docs:
            db[name].insert_many(docs)
        print(f"{name}: {len(docs)} docs")

    dq_file = REPORTS / "dq_report.json"
    if dq_file.exists():
        db.dq_report.drop(); db.dq_report.insert_one(json.loads(dq_file.read_text()))
    create_indexes(db)
    print("indexes:", sorted(db.images.index_information().keys()))
    return db


if __name__ == "__main__":
    main()
