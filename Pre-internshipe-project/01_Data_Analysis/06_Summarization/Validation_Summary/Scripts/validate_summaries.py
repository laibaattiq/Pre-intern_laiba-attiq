import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
AI_ROOT = BASE_DIR.parent.parent.parent
ART_EMB_PATH = AI_ROOT / "02_Feature_Engineering/02_Embeddings/Results/embeddings.npy"
META_CSV_PATH = AI_ROOT / "02_Feature_Engineering/02_Embeddings/Results/metadata.csv"

SUM_EMB_PATH = BASE_DIR / "Summary_Embeddings/summary_embeddings.npy"
SUM_INFO_PATH = BASE_DIR / "Summary_Embeddings/summary_embeddings_info.json"
SCORES_CSV = BASE_DIR / "Results/summary_validation_scores.csv"
REPORT_JSON = BASE_DIR / "Metadata/summary_validation_report.json"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    df = pd.read_csv(META_CSV_PATH, usecols=["news_url", "category", "title", "summary"], dtype=str).fillna("")
    art_emb = np.load(ART_EMB_PATH, mmap_mode="r")

    if args.limit and args.limit < len(df):
        per_cat = max(1, args.limit // df["category"].nunique())
        idx = (
            df.groupby("category", group_keys=False)
            .apply(lambda g: g.sample(n=min(per_cat, len(g)), random_state=42), include_groups=False)
            .index.to_numpy()
        )
        df = df.iloc[idx].reset_index(drop=True)
        art_emb = np.asarray(art_emb[idx], dtype=np.float32)
    else:
        art_emb = np.asarray(art_emb, dtype=np.float32)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model.max_seq_length = 96
    sum_emb = model.encode(
        df["summary"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    np.save(SUM_EMB_PATH, sum_emb)
    SUM_INFO_PATH.write_text(json.dumps({
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "num_summaries": int(sum_emb.shape[0]),
        "embedding_dim": int(sum_emb.shape[1]),
        "l2_normalized": True,
    }, indent=2), encoding="utf-8")

    scores = np.sum(art_emb * sum_emb, axis=1)
    df["cosine_similarity"] = np.round(scores, 4)
    df["validation_status"] = np.where(
        scores >= 0.50, "VALID_HIGH",
        np.where(scores >= 0.30, "ACCEPTABLE", "LOW_SIMILARITY")
    )
    df[["news_url", "title", "cosine_similarity", "validation_status"]].to_csv(
        SCORES_CSV, index=False, encoding="utf-8"
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "total_articles_validated": int(len(df)),
        "mean_cosine_similarity": round(float(scores.mean()), 4),
        "median_cosine_similarity": round(float(np.median(scores)), 4),
        "min_cosine_similarity": round(float(scores.min()), 4),
        "max_cosine_similarity": round(float(scores.max()), 4),
        "valid_high_ge_0_50": int((scores >= 0.50).sum()),
        "acceptable_0_30_to_0_50": int(((scores >= 0.30) & (scores < 0.50)).sum()),
        "low_similarity_lt_0_30": int((scores < 0.30).sum()),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("VALIDATION_COMPLETE:", json.dumps(report))

if __name__ == "__main__":
    main()
