"""Data access layer for the dashboard.

Primary backend : MongoDB (indexed search).
Fallback backend: local Parquet files (so the demo still works if Mongo is down).
"""
import json, os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("LOCAL_DATA_DIR", ROOT / "data"))
REPORTS = Path(os.getenv("MEDDATA_REPORTS", ROOT / "reports"))
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "meddata")


def _norm_concepts(c):
    return [dict(x) for x in c] if c is not None else []


class DataAccess:
    def __init__(self):
        self.db, self.backend = None, "parquet"
        try:
            from pymongo import MongoClient
            client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            if client[MONGO_DB].images.estimated_document_count() > 0:
                self.db, self.backend = client[MONGO_DB], "mongodb"
        except Exception:
            pass
        self._silver = None

    # ---------- gold tables ----------
    def table(self, name: str) -> pd.DataFrame:
        if self.db is not None:
            return pd.DataFrame(list(self.db[name].find({}, {"_id": 0})))
        return pd.read_parquet(DATA / "gold" / name)

    def dq(self) -> dict:
        if self.db is not None:
            d = self.db.dq_report.find_one({}, {"_id": 0})
            if d:
                return d
        f = REPORTS / "dq_report.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def silver(self) -> pd.DataFrame:
        if self._silver is None:
            self._silver = pd.read_parquet(DATA / "curated" / "images_metadata")
        return self._silver

    # ---------- search ----------
    def search(self, text="", splits=None, modality=None, cui=None, limit=12) -> list[dict]:
        splits = splits or ["train", "valid", "test"]
        if self.db is not None:
            q = {"split": {"$in": splits}}
            proj = {"caption": 1, "split": 1, "modality": 1, "concepts": 1, "image_relpath": 1}
            if modality and modality != "All":
                q["modality"] = modality
            if cui:
                q["concepts.cui"] = cui
            if text:
                q["$text"] = {"$search": text}
                proj["score"] = {"$meta": "textScore"}
                cur = self.db.images.find(q, proj).sort([("score", {"$meta": "textScore"})])
            else:
                cur = self.db.images.find(q, proj)
            return list(cur.limit(limit))
        df = self.silver()
        df = df[df["split"].isin(splits)]
        if modality and modality != "All":
            df = df[df["modality"] == modality]
        if cui:
            df = df[df["concepts"].apply(lambda cs: any(c["cui"] == cui for c in cs))]
        for w in text.lower().split():
            df = df[df["caption_clean"].str.contains(w, regex=False)]
        out = df.head(limit).to_dict("records")
        for r in out:
            r["_id"] = r["image_id"]; r["concepts"] = _norm_concepts(r["concepts"])
        return out
