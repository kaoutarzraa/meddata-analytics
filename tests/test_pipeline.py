"""End-to-end test on a tiny synthetic dataset (runs Spark in local mode, ~1 min)."""
import os, subprocess, sys, json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lake")
    env = {**os.environ, "MEDDATA_BASE": f"file://{tmp}", "MEDDATA_REPORTS": str(tmp / "reports"),
           "MONGO_URI": "mock", "PYTHONPATH": str(ROOT / "etl")}
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, env=env, check=True,
                                    capture_output=True, text=True)
    run("scripts/generate_sample_data.py", "--n", "60", "--out", str(tmp))
    run("etl/01_bronze_to_silver.py")
    run("etl/02_analytics.py")
    return tmp


def test_silver_row_count_and_dedup(lake):
    df = pd.read_parquet(lake / "curated" / "images_metadata")
    assert len(df) == 60                       # defects removed
    assert df.image_id.is_unique
    assert (df.word_count > 0).all()


def test_dq_report_detects_injected_defects(lake):
    dq = json.loads((lake / "reports" / "dq_report.json").read_text())
    assert dq["null_caption"] == 3 and dq["short_caption_le5"] >= 3
    assert dq["rows_clean"] == 60 and dq["unknown_cuis_rows"] >= 1


def test_concepts_and_modality(lake):
    df = pd.read_parquet(lake / "curated" / "images_metadata")
    assert (df.n_concepts >= 3).all()
    assert set(df.modality) <= {"CT", "MRI", "X-ray", "Ultrasound", "PET", "Angiography"}
    assert df.concepts.apply(lambda c: all("name" in x for x in c)).all()


def test_gold_tables_exist(lake):
    for t in ["concept_freq", "word_freq", "split_stats", "modality_stats", "cooccurrence"]:
        assert len(pd.read_parquet(lake / "gold" / t)) > 0
    assert pd.read_parquet(lake / "gold" / "split_stats").n_images.sum() == 60
