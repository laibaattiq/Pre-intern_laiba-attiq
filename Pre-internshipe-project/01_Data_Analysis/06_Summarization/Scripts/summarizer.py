import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
CFG = json.loads((BASE_DIR / "../Metadata/config.json").read_text(encoding="utf-8"))

def load_api_key(env_path):
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    return os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or ""

def enforce_max_sentences(text, max_sents=5):
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return " ".join(sents[:max_sents])

def summarize_batch(batch_df, api_key, model_name="gemini-2.5-flash-lite"):
    items = "\n\n".join(
        f"[{i}] Title: {row['title']}\nArticle: {row['content'][:CFG['max_input_chars']]}"
        for i, (_, row) in enumerate(batch_df.iterrows())
    )
    prompt = (
        f"Summarize each of the {len(batch_df)} news articles below in 3 to {CFG['max_sentences']} clear sentences. "
        "Ignore ads or boilerplate. Return ONLY a JSON array of strings in the exact same order.\n\n"
        f"{items}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    resp = requests.post(
        url,
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": CFG["temperature"],
                "maxOutputTokens": CFG["max_tokens"] * len(batch_df),
                "responseMimeType": "application/json",
            },
        },
        timeout=45,
    )
    resp.raise_for_status()
    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    arr = json.loads(txt)
    return [enforce_max_sentences(x, CFG["max_sentences"]) for x in arr]

def main():
    api_key = load_api_key(BASE_DIR.parent.parent.parent / ".env")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")
    input_csv = (BASE_DIR / "../Metadata" / CFG["input_csv"]).resolve()
    output_csv = (BASE_DIR / "../Metadata" / CFG["output_csv"]).resolve()
    summary_json = (BASE_DIR / "../Metadata" / CFG["summary_json"]).resolve()
    df = pd.read_csv(input_csv, dtype=str).fillna("")
    summaries = [""] * len(df)
    bs = int(CFG["batch_size"])
    batches = [(i, df.iloc[i : i + bs]) for i in range(0, len(df), bs)]
    with ThreadPoolExecutor(max_workers=int(CFG["max_workers"])) as ex:
        futs = {ex.submit(summarize_batch, bdf, api_key): start for start, bdf in batches}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Summarizing"):
            start = futs[fut]
            try:
                res = fut.result()
                for offset, s in enumerate(res):
                    summaries[start + offset] = s
            except Exception:
                pass
    df["summary"] = summaries
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_articles": int(len(df)),
        "summarized_non_empty": int((df["summary"].str.strip() != "").sum()),
        "max_sentences": int(CFG["max_sentences"]),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! Summaries saved:", summary["summarized_non_empty"])

if __name__ == "__main__":
    main()
