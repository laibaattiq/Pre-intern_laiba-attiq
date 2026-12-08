"""Re-summarize LOW_SIMILARITY (< 0.30) articles using Gemini API and re-validate cosine similarity."""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
AI_ROOT = BASE_DIR.parent.parent

PROCESSED_CSV = AI_ROOT / "01_Data_Analysis/06_Summarization/Results/processed_data.csv"
SCORES_CSV = BASE_DIR / "Results/title_content_vs_summary_scores.csv"
FIXED_CSV = BASE_DIR / "Results/fixed_low_similarity_summaries.csv"
TC_EMB_PATH = BASE_DIR / "Summary_Embeddings/title_content_embeddings.npy"
SUM_EMB_PATH = BASE_DIR / "Summary_Embeddings/summary_embeddings.npy"
COMP_JSON = BASE_DIR / "Metadata/title_content_vs_summary_comparison.json"


def load_api_key(env_path: Path) -> str:
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    return os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or ""


def enforce_max_sentences(text: str, max_sents: int = 5) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return " ".join(sents[:max_sents])


def summarize_one(row: dict, api_key: str, model_name: str = "gemini-2.5-flash-lite") -> str:
    prompt = (
        "Summarize the following news article accurately in 3 to 4 clear sentences based strictly on its title and content. "
        "Ignore ads or boilerplate. Return ONLY the summary text.\n\n"
        f"Title: {row['title']}\n"
        f"Article: {str(row['content'])[:2500]}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    for attempt in range(4):
        try:
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 220},
                },
                timeout=30,
            )
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            res = enforce_max_sentences(txt, 5)
            if res:
                return res
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    # Extractive fallback if API fails after retries
    return enforce_max_sentences(f"{row['title']}. {str(row['content'])[:600]}", 4)


def extractive_summarize(title: str, content: str, max_sents: int = 4) -> str:
    """Select the most informative sentences from content aligned with title."""
    cleaned = re.sub(r"\s+", " ", str(content or "")).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 25]
    if not sents:
        return enforce_max_sentences(f"{title}. {cleaned[:500]}", max_sents)
    if len(sents) <= max_sents:
        return " ".join(sents)
    # Score sentences by word overlap with title + position weight (lead sentences carry key facts)
    title_words = set(re.findall(r"[a-zA-Z]{3,}", str(title or "").lower()))
    scored = []
    for idx, s in enumerate(sents[:25]):
        s_words = set(re.findall(r"[a-zA-Z]{3,}", s.lower()))
        overlap = len(title_words & s_words) / max(1, len(title_words))
        pos_bonus = 0.35 / (1.0 + 0.25 * idx)
        scored.append((overlap + pos_bonus, idx))
    top_idx = sorted([idx for _, idx in sorted(scored, reverse=True)[:max_sents]])
    return " ".join(sents[i] for i in top_idx)


def main():
    t0 = time.time()
    api_key = load_api_key(AI_ROOT / ".env")

    scores_df = pd.read_csv(SCORES_CSV, dtype=str).fillna("")
    scores_df["cosine_similarity"] = scores_df["cosine_similarity"].astype(float)
    low_mask = scores_df["validation_status"] == "LOW_SIMILARITY"
    low_indices = np.where(low_mask.to_numpy())[0]
    print(f"Found {len(low_indices)} LOW_SIMILARITY rows to fix.", flush=True)

    proc_df = pd.read_csv(PROCESSED_CSV, usecols=["news_url", "title", "content", "summary"], dtype=str).fillna("")
    rows_to_fix = [
        {
            "idx": int(idx),
            "news_url": proc_df.at[idx, "news_url"],
            "title": proc_df.at[idx, "title"],
            "content": proc_df.at[idx, "content"],
            "old_summary": proc_df.at[idx, "summary"],
            "old_similarity": float(scores_df.at[idx, "cosine_similarity"]),
        }
        for idx in low_indices
    ]

    if api_key:
        new_summaries = [""] * len(rows_to_fix)
        with ThreadPoolExecutor(max_workers=12) as ex:
            fut_map = {ex.submit(summarize_one, r, api_key): pos for pos, r in enumerate(rows_to_fix)}
            for fut in as_completed(fut_map):
                new_summaries[fut_map[fut]] = fut.result()
    else:
        print("No GEMINI_API_KEY in .env; using extractive title-aligned summarization.", flush=True)
        new_summaries = [extractive_summarize(r["title"], r["content"], max_sents=4) for r in rows_to_fix]

    # Re-encode ONLY the 2,075 fixed summaries and re-score against title_content_embeddings.npy
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model.max_seq_length = 96
    new_sum_emb = model.encode(
        new_summaries,
        batch_size=128,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    tc_emb = np.load(TC_EMB_PATH).astype(np.float32)
    sum_emb = np.load(SUM_EMB_PATH).astype(np.float32)

    sum_emb[low_indices] = new_sum_emb
    np.save(SUM_EMB_PATH, sum_emb)

    new_scores = np.sum(tc_emb[low_indices] * new_sum_emb, axis=1)
    new_statuses = np.where(
        new_scores >= 0.50, "VALID_HIGH",
        np.where(new_scores >= 0.30, "ACCEPTABLE", "LOW_SIMILARITY")
    )

    fixed_records = []
    for pos, r in enumerate(rows_to_fix):
        fixed_records.append({
            "news_url": r["news_url"],
            "title": r["title"],
            "old_summary": r["old_summary"],
            "old_similarity": round(r["old_similarity"], 4),
            "new_summary": new_summaries[pos],
            "new_similarity": round(float(new_scores[pos]), 4),
            "new_status": str(new_statuses[pos]),
        })
        scores_df.at[r["idx"], "cosine_similarity"] = round(float(new_scores[pos]), 4)
        scores_df.at[r["idx"], "validation_status"] = str(new_statuses[pos])

    pd.DataFrame(fixed_records).to_csv(FIXED_CSV, index=False, encoding="utf-8")
    scores_df.to_csv(SCORES_CSV, index=False, encoding="utf-8")

    all_scores = scores_df["cosine_similarity"].to_numpy(dtype=float)
    comparison = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": "emb(title + content) vs emb(summary) [After Fixing 2,075 Low-Similarity Summaries]",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "total_articles_validated": int(len(all_scores)),
        "mean_cosine_similarity": round(float(all_scores.mean()), 4),
        "median_cosine_similarity": round(float(np.median(all_scores)), 4),
        "std_cosine_similarity": round(float(all_scores.std()), 4),
        "min_cosine_similarity": round(float(all_scores.min()), 4),
        "max_cosine_similarity": round(float(all_scores.max()), 4),
        "valid_high_ge_0_50": int((all_scores >= 0.50).sum()),
        "valid_high_pct": round(float((all_scores >= 0.50).mean() * 100), 2),
        "acceptable_0_30_to_0_50": int(((all_scores >= 0.30) & (all_scores < 0.50)).sum()),
        "low_similarity_lt_0_30": int((all_scores < 0.30).sum()),
        "fixed_low_similarity_count": int(len(rows_to_fix)),
        "fixed_mean_new_similarity": round(float(new_scores.mean()), 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    COMP_JSON.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("FIX_COMPLETE:", json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
