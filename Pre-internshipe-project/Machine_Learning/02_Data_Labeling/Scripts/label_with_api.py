"""Label news articles using Title + Summary + Clustering (MiniBatch_KMeans) via Gemini API."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


def load_env(env_path: Path) -> dict[str, str]:
    env_vars: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env_vars[k.strip()] = v.strip()
    return env_vars


def label_clusters_with_api(
    df: pd.DataFrame,
    cluster_col: str,
    api_keys: list[str],
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[int, dict]:
    """Send each cluster's representative Title + Summary samples to Gemini API for cluster labeling."""
    cluster_blocks = []
    for cid in sorted(df[cluster_col].unique()):
        if int(cid) == -1:
            continue
        sub = df[df[cluster_col] == cid].head(5)
        samples = " | ".join(
            f"{str(r['title'])[:100]} — {str(r['summary'])[:120]}"
            for _, r in sub.iterrows()
        )
        cluster_blocks.append(f"Cluster {cid} ({(df[cluster_col] == cid).sum()} articles): {samples}")

    prompt = (
        "You are an expert news taxonomy analyst. Based on the Title, Summary, and Cluster ID below, "
        "assign one clear category label (from: Energy, Health, Politics, Sports, Technology) to each cluster.\n"
        "Return ONLY a JSON array of objects with keys: 'cluster_id' (int), 'api_label' (str), 'description' (str).\n\n"
        + "\n\n".join(cluster_blocks)
    )

    for key in api_keys:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
        resp = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            },
            timeout=45,
        )
        if resp.status_code == 200:
            txt = "".join(p.get("text", "") for p in resp.json()["candidates"][0]["content"]["parts"])
            arr = json.loads(txt)
            return {int(item["cluster_id"]): item for item in arr}
        time.sleep(1.5)

    raise RuntimeError("All Gemini API keys failed or hit rate limit (429).")


def main() -> None:
    here = Path(__file__).resolve().parent
    ai_root = here.parents[1].parent  # AI_Project root
    env_vars = load_env(Path(r"C:/Users/User/OneDrive/Desktop/projecct/.env"))
    raw_keys = os.getenv("LLM_API_KEYS", "") or env_vars.get("LLM_API_KEYS", "") or env_vars.get("LLM_API_KEY", "")
    api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    model_name = env_vars.get("LLM_MODEL", "gemini-3.5-flash-lite").strip()

    meta = pd.read_csv(ai_root / "02_Feature_Engineering/02_Embeddings/metadata.csv", dtype=str).fillna("")
    clbl = pd.read_csv(here.parent / "01_News_Clustering/results/MiniBatch_KMeans/cluster_labels.csv")["cluster_id"].values

    df = pd.DataFrame({
        "article_idx": np.arange(len(meta)),
        "news_url": meta["news_url"],
        "title": meta["title"],
        "summary": meta["summary"],
        "source": meta["source"],
        "cluster_id": clbl,
    })

    print(f"Loaded {len(df):,} articles (Title + Summary + Cluster ID). Calling Gemini API ({model_name})...")
    api_map = label_clusters_with_api(df, "cluster_id", api_keys, model_name=model_name)
    df["category"] = df["cluster_id"].map(lambda c: api_map.get(int(c), {}).get("api_label", "Unknown"))

    out_csv = here / "api_labeled_from_clusters.csv"
    df.to_csv(out_csv, index=False, lineterminator="\n")
    (here / "api_labeling_summary.json").write_text(json.dumps(api_map, indent=2), encoding="utf-8")
    print(f"Saved {out_csv} and api_labeling_summary.json!")


if __name__ == "__main__":
    main()
