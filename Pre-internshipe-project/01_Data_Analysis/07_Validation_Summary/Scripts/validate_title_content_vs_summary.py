"""Separate Validation Script: Title+Content Embeddings vs Summary Embeddings (all 100,000 articles)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
AI_ROOT = BASE_DIR.parent.parent
PROCESSED_CSV = AI_ROOT / "01_Data_Analysis/06_Summarization/Results/processed_data.csv"

TC_EMB_PATH = BASE_DIR / "Summary_Embeddings/title_content_embeddings.npy"
SUM_EMB_PATH = BASE_DIR / "Summary_Embeddings/summary_embeddings.npy"

TC_INFO_JSON = BASE_DIR / "Metadata/title_content_embeddings_info.json"
SUM_INFO_JSON = BASE_DIR / "Metadata/summary_embeddings_info.json"
COMPARISON_JSON = BASE_DIR / "Metadata/title_content_vs_summary_comparison.json"
PREV_REPORT_JSON = BASE_DIR / "Metadata/summary_validation_report.json"

SCORES_CSV = BASE_DIR / "Results/title_content_vs_summary_scores.csv"


def main():
    t0 = time.time()
    df = pd.read_csv(PROCESSED_CSV, usecols=["news_url", "title", "content", "summary"], dtype=str).fillna("")
    n = len(df)
    print(f"Loaded {n:,} articles from {PROCESSED_CSV.name}", flush=True)

    # 1. Encode Title + Content embeddings (all 100,000)
    tc_texts = (df["title"] + ". " + df["content"].str[:1200]).tolist()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model.max_seq_length = 96

    chunk_size = 10000
    tc_parts = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        t_c = time.time()
        part = model.encode(
            tc_texts[start:end],
            batch_size=256,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        tc_parts.append(part)
        print(f"Encoded Title+Content {end:,}/{n:,} in {time.time()-t_c:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    tc_emb = np.vstack(tc_parts)
    np.save(TC_EMB_PATH, tc_emb)

    tc_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "input_text": "title + content[:1200]",
        "num_articles": int(tc_emb.shape[0]),
        "embedding_dim": int(tc_emb.shape[1]),
        "dtype": "float32",
        "l2_normalized": True,
        "output_file": "Summary_Embeddings/title_content_embeddings.npy",
    }
    TC_INFO_JSON.write_text(json.dumps(tc_info, indent=2), encoding="utf-8")

    # 2. Load or encode Summary embeddings (all 100,000)
    if SUM_EMB_PATH.exists():
        sum_emb = np.load(SUM_EMB_PATH).astype(np.float32)
        assert sum_emb.shape[0] == n, f"Expected {n} summary embeddings, got {sum_emb.shape[0]}"
        sum_source = "loaded_existing_100k"
    else:
        sum_emb = model.encode(
            df["summary"].tolist(),
            batch_size=256,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(SUM_EMB_PATH, sum_emb)
        sum_source = "encoded_fresh_100k"

    sum_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "input_text": "summary",
        "num_articles": int(sum_emb.shape[0]),
        "embedding_dim": int(sum_emb.shape[1]),
        "dtype": "float32",
        "l2_normalized": True,
        "source": sum_source,
        "output_file": "Summary_Embeddings/summary_embeddings.npy",
    }
    SUM_INFO_JSON.write_text(json.dumps(sum_info, indent=2), encoding="utf-8")

    # 3. Compare emb(title + content) vs emb(summary)
    scores = np.sum(tc_emb * sum_emb, axis=1)
    df["cosine_similarity"] = np.round(scores, 4)
    df["validation_status"] = np.where(
        scores >= 0.50, "VALID_HIGH",
        np.where(scores >= 0.30, "ACCEPTABLE", "LOW_SIMILARITY")
    )
    df[["news_url", "title", "cosine_similarity", "validation_status"]].to_csv(
        SCORES_CSV, index=False, encoding="utf-8"
    )

    prev_mean = None
    if PREV_REPORT_JSON.exists():
        prev_mean = json.loads(PREV_REPORT_JSON.read_text(encoding="utf-8")).get("mean_cosine_similarity")

    comparison = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": "emb(title + content) vs emb(summary)",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "total_articles_validated": int(n),
        "mean_cosine_similarity": round(float(scores.mean()), 4),
        "median_cosine_similarity": round(float(np.median(scores)), 4),
        "std_cosine_similarity": round(float(scores.std()), 4),
        "min_cosine_similarity": round(float(scores.min()), 4),
        "max_cosine_similarity": round(float(scores.max()), 4),
        "valid_high_ge_0_50": int((scores >= 0.50).sum()),
        "valid_high_pct": round(float((scores >= 0.50).mean() * 100), 2),
        "acceptable_0_30_to_0_50": int(((scores >= 0.30) & (scores < 0.50)).sum()),
        "low_similarity_lt_0_30": int((scores < 0.30).sum()),
        "previous_entity_enriched_mean_similarity": prev_mean,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    COMPARISON_JSON.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("COMPARISON_COMPLETE:", json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
