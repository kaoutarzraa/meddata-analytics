"""Download the REAL ROCOv2 dataset from Hugging Face and export it to the raw-zone layout.

    pip install datasets pillow
    python scripts/download_rocov2.py --out data --limit 5000     # subset for development
    python scripts/download_rocov2.py --out data                  # full dataset (~80k images)

Needs internet. Check the column names printed at start-up: the code expects
image / image_id / caption / cui. If they differ, adapt COLS below.
The concept-name dictionary (CUI -> name) is NOT in this HF dataset; get it from the official
Zenodo record of ROCOv2 and save it as data/raw/metadata/cui_names.csv with header CUI,Name.
The ETL still works without it (names fall back to the CUI code).
"""
import argparse, csv
from pathlib import Path
from datasets import load_dataset

COLS = {"image": "image", "id": "image_id", "caption": "caption", "cui": "cui"}
HF_SPLITS = {"train": "train", "validation": "valid", "test": "test"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--limit", type=int, default=None, help="max images per split")
a = ap.parse_args()

ds = load_dataset("eltorio/ROCOv2-radiology")
print("Columns:", ds["train"].column_names)
meta = Path(a.out) / "raw" / "metadata"; meta.mkdir(parents=True, exist_ok=True)

for hf_split, split in HF_SPLITS.items():
    if hf_split not in ds:
        continue
    img_dir = Path(a.out) / "raw" / "images" / split; img_dir.mkdir(parents=True, exist_ok=True)
    with open(meta / f"{split}_captions.csv", "w", newline="") as fc, \
         open(meta / f"{split}_concepts.csv", "w", newline="") as fk:
        wc, wk = csv.writer(fc), csv.writer(fk)
        wc.writerow(["ID", "Caption"]); wk.writerow(["ID", "CUIs"])
        for i, row in enumerate(ds[hf_split]):
            if a.limit and i >= a.limit:
                break
            iid = row[COLS["id"]]
            row[COLS["image"]].convert("RGB").save(img_dir / f"{iid}.jpg", quality=90)
            wc.writerow([iid, row[COLS["caption"]]])
            cui = row[COLS["cui"]]
            wk.writerow([iid, ";".join(cui) if isinstance(cui, list) else cui])
    print("exported", split)
