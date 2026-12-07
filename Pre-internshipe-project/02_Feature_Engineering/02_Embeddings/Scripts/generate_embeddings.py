import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CFG = json.loads((BASE_DIR / "../Metadata/config.json").read_text(encoding="utf-8"))

def build_text(title, content, orgs, persons, gpes):
    ents = []
    for raw in (orgs, persons, gpes):
        if raw:
            ents.extend([x.strip() for x in raw.split(";") if x.strip()][:4])
    ent_str = ", ".join(dict.fromkeys(ents))
    body = content[:1500]
    if ent_str:
        return f"{title}. {body} [Entities: {ent_str}]"
    return f"{title}. {body}"

def main():
    t0 = time.time()
    ner_csv = (BASE_DIR / CFG["input_csv"]).resolve()
    content_csv = (BASE_DIR / CFG["content_csv"]).resolve()
    out_npy = (BASE_DIR / CFG["output_npy"]).resolve()
    out_meta = (BASE_DIR / CFG["output_metadata_csv"]).resolve()
    summary_json = (BASE_DIR / CFG["summary_json"]).resolve()
    df = pd.read_csv(ner_csv, dtype=str).fillna("")
    if "content" not in df.columns and content_csv.exists():
        cdf = pd.read_csv(content_csv, usecols=["news_url", "content"], dtype=str).fillna("")
        df = df.merge(cdf.drop_duplicates("news_url"), on="news_url", how="left").fillna("")
    body_col = df["content"] if "content" in df.columns else df["summary"]
    texts = [
        build_text(t, c, o, p, g)
        for t, c, o, p, g in zip(df["title"], body_col, df["entities_org"], df["entities_person"], df["entities_gpe"])
    ]
    model = SentenceTransformer(CFG["model_name"], device="cpu")
    emb = model.encode(
        texts,
        batch_size=int(CFG["batch_size"]),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(CFG["normalize_embeddings"]),
    ).astype(np.float32)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, emb)
    meta_cols = [c for c in ["news_url", "domain", "source", "category", "title", "published_time_utc", "summary", "entities_org", "entities_person", "entities_gpe"] if c in df.columns]
    df[meta_cols].to_csv(out_meta, index=False, encoding="utf-8")
    norms = np.linalg.norm(emb[:1000], axis=1)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": CFG["model_name"],
        "input_format": CFG["input_format"],
        "num_articles": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "dtype": str(emb.dtype),
        "l2_normalized": bool(np.allclose(norms, 1.0, atol=1e-4)),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Embeddings saved:", emb.shape)

if __name__ == "__main__":
    main()
