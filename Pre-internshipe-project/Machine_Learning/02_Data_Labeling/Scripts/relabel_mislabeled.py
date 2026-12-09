"""Re-label the 12,486 mislabeled news articles again using Gemini API key (.env) with Title + Summary only and strict validation (VALID_CATEGORIES, JSON schema, article_idx match, and low-confidence < 0.70 recheck)."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

VALID_CATEGORIES = ["Energy", "Health", "Politics", "Sports", "Technology"]
VALID_CAT_MAP = {c.lower(): c for c in VALID_CATEGORIES}

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "Results"
META_DIR = BASE_DIR / "Metadata"
AI_ROOT = BASE_DIR.parent.parent

INPUT_CSV = RESULTS_DIR / "mislabeled_data.csv"
CHECKPOINT_JSONL = META_DIR / "relabeling_checkpoint.jsonl"
OUTPUT_CSV = RESULTS_DIR / "relabeled_mislabeled_data.csv"
REPORT_JSON = META_DIR / "relabeling_report.json"
ENV_PATH = AI_ROOT / ".env"

BATCH_SIZE = 80
MAX_WORKERS = 4
LOW_CONF_THRESHOLD = 0.70

SYSTEM_PROMPT = """You are an expert news classification system. Classify each news article into EXACTLY ONE of these 5 categories based ONLY on its Title and Summary:

1. Energy: Oil, gas, coal, solar, wind, renewables, power grids, electricity, climate/carbon emissions, energy markets, batteries/EV energy transition.
2. Health: Medicine, healthcare, diseases, mental health, nutrition, medical research, public health, pharma, hospitals, fitness/wellness.
3. Politics: Government, elections, legislation, courts, public policy, geopolitics, international relations, civil rights, political commentary, regulation.
4. Sports: Athletes, teams, leagues (NBA, NFL, UFC, soccer, Olympics, etc.), matches, tournaments, coaching, sports business/contracts.
5. Technology: Software, AI, hardware, startups, cybersecurity, consumer gadgets, social media platforms, internet, computing, science/space tech.

Rules:
- Base your decision strictly on the primary topic of the Title and Summary.
- Return ONLY a valid JSON array with one object per input article.
- Each object MUST have:
  - "article_idx": integer (exact ID from input)
  - "category": string (EXACTLY one of: "Energy", "Health", "Politics", "Sports", "Technology")
  - "confidence": number between 0.0 and 1.0"""


def load_env(env_path: Path) -> dict[str, str]:
    env_vars: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env_vars[k.strip()] = v.strip()
    return env_vars


def get_api_config() -> tuple[list[str], str]:
    env_vars = load_env(ENV_PATH)
    raw = ",".join([
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("LLM_API_KEYS", ""),
        os.getenv("LLM_API_KEY", ""),
        env_vars.get("GEMINI_API_KEY", ""),
        env_vars.get("LLM_API_KEYS", ""),
        env_vars.get("LLM_API_KEY", ""),
    ])
    keys = list(dict.fromkeys(k.strip() for k in raw.split(",") if k.strip()))
    if not keys:
        raise RuntimeError(f"No API keys found in {ENV_PATH}")
    model = os.getenv("LLM_MODEL") or env_vars.get("LLM_MODEL", "gemini-3.5-flash-lite")
    return keys, model.strip()


def call_gemini(prompt: str, keys: list[str], model: str, key_offset: int = 0) -> list[dict]:
    last_err: Exception | None = None
    for attempt in range(10):
        key = keys[(key_offset + attempt) % len(keys)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        try:
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                txt = "".join(
                    p.get("text", "")
                    for p in data["candidates"][0]["content"]["parts"]
                )
                parsed = json.loads(txt)
                if isinstance(parsed, dict) and "items" in parsed:
                    parsed = parsed["items"]
                if not isinstance(parsed, list):
                    raise ValueError(f"Expected JSON list, got {type(parsed).__name__}")
                return parsed
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(30.0, 2.0 * (2 ** min(attempt, 4)))
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0, 1.0 * (attempt + 1)))
    raise RuntimeError(f"Gemini call failed after retries: {last_err}")


def validate_items(raw_items: list[dict], expected_ids: set[int]) -> dict[int, dict]:
    valid: dict[int, dict] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("article_idx"))
        except (TypeError, ValueError):
            continue
        if idx not in expected_ids:
            continue
        cat_raw = str(item.get("category", "")).strip().lower()
        cat = VALID_CAT_MAP.get(cat_raw)
        if not cat:
            continue
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, round(conf, 4)))
        reason = str(item.get("reason", "")).strip()[:200]
        valid[idx] = {
            "article_idx": idx,
            "api_category": cat,
            "api_confidence": conf,
            "api_reason": reason,
        }
    return valid


def format_batch_prompt(rows: list[dict], verify_mode: bool = False) -> str:
    articles = []
    for r in rows:
        title = str(r["title"])[:150].replace("\n", " ").strip()
        summary = str(r["summary"])[:300].replace("\n", " ").strip()
        articles.append({
            "article_idx": int(r["article_idx"]),
            "title": title,
            "summary": summary,
        })
    prefix = (
        "RE-VERIFY CAREFULLY: Previous pass had low confidence. Re-read Title and Summary carefully and pick the single strongest category.\n"
        if verify_mode
        else "Classify these articles:\n"
    )
    return prefix + json.dumps(articles, ensure_ascii=False)


def process_batch(
    rows: list[dict],
    keys: list[str],
    model: str,
    batch_num: int,
    verify_mode: bool = False,
) -> dict[int, dict]:
    expected_ids = {int(r["article_idx"]) for r in rows}
    prompt = format_batch_prompt(rows, verify_mode=verify_mode)
    raw = call_gemini(prompt, keys, model, key_offset=batch_num)
    valid = validate_items(raw, expected_ids)

    # Retry any missing or invalid items in smaller sub-batches
    missing_ids = expected_ids - set(valid.keys())
    if missing_ids:
        missing_rows = [r for r in rows if int(r["article_idx"]) in missing_ids]
        for sub_start in range(0, len(missing_rows), 5):
            sub = missing_rows[sub_start : sub_start + 5]
            sub_ids = {int(r["article_idx"]) for r in sub}
            try:
                sub_raw = call_gemini(
                    format_batch_prompt(sub, verify_mode=True),
                    keys,
                    model,
                    key_offset=batch_num + 1,
                )
                valid.update(validate_items(sub_raw, sub_ids))
            except Exception:
                pass
    return valid


def load_checkpoint() -> dict[int, dict]:
    done: dict[int, dict] = {}
    if CHECKPOINT_JSONL.exists():
        for line in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done[int(rec["article_idx"])] = rec
            except Exception:
                continue
    return done


def main() -> None:
    keys, model = get_api_config()
    df = pd.read_csv(INPUT_CSV, dtype={"title": str, "summary": str, "source": str}).fillna("")
    total = len(df)
    print(f"Loaded {total:,} mislabeled articles | Model: {model} | Keys: {len(keys)}")

    done = load_checkpoint()
    if done:
        print(f"Resuming from checkpoint: {len(done):,} already labeled.")

    remaining_rows = [
        row.to_dict()
        for _, row in df.iterrows()
        if int(row["article_idx"]) not in done
    ]

    lock = threading.Lock()
    if remaining_rows:
        batches = [
            remaining_rows[i : i + BATCH_SIZE]
            for i in range(0, len(remaining_rows), BATCH_SIZE)
        ]
        print(f"Pass 1: Processing {len(remaining_rows):,} articles in {len(batches)} batches (workers={MAX_WORKERS})...")
        t0 = time.time()
        completed_batches = 0

        with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {
                    ex.submit(process_batch, b, keys, model, idx, False): idx
                    for idx, b in enumerate(batches)
                }
                for fut in as_completed(futures):
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"  [WARN] Pass 1 batch failed (will retry in Pass 2): {exc}")
                        continue
                    with lock:
                        for idx, rec in res.items():
                            rec["validation_status"] = (
                                "verified" if rec["api_confidence"] >= LOW_CONF_THRESHOLD else "needs_recheck"
                            )
                            done[idx] = rec
                            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ckpt_f.flush()
                        completed_batches += 1
                        if completed_batches % 5 == 0 or completed_batches == len(batches):
                            elapsed = time.time() - t0
                            print(
                                f"  Batch {completed_batches}/{len(batches)} | "
                                f"Labeled: {len(done):,}/{total:,} | Elapsed: {elapsed:.1f}s"
                            )

    # Pass 2: Re-verify low-confidence or any still-missing articles
    low_conf_rows = [
        row.to_dict()
        for _, row in df.iterrows()
        if int(row["article_idx"]) not in done
        or done[int(row["article_idx"])].get("validation_status") == "needs_recheck"
    ]
    if low_conf_rows:
        print(f"Pass 2 (Validation Recheck): {len(low_conf_rows):,} low-confidence/missing articles...")
        recheck_batches = [
            low_conf_rows[i : i + 10]
            for i in range(0, len(low_conf_rows), 10)
        ]
        with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {
                    ex.submit(process_batch, b, keys, model, idx + 1000, True): idx
                    for idx, b in enumerate(recheck_batches)
                }
                for fut in as_completed(futures):
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"  [WARN] Pass 2 batch failed: {exc}")
                        continue
                    with lock:
                        for idx, rec in res.items():
                            rec["validation_status"] = "rechecked_verified"
                            done[idx] = rec
                            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ckpt_f.flush()

    # Merge back onto df in original order
    api_cats, api_confs, api_reasons, val_statuses = [], [], [], []
    for _, row in df.iterrows():
        idx = int(row["article_idx"])
        rec = done.get(idx)
        if rec:
            api_cats.append(rec["api_category"])
            api_confs.append(rec["api_confidence"])
            api_reasons.append(rec["api_reason"])
            val_statuses.append(rec.get("validation_status", "verified"))
        else:
            api_cats.append("UNLABELED")
            api_confs.append(0.0)
            api_reasons.append("API failed to return valid label")
            val_statuses.append("failed")

    out_df = df.copy()
    out_df["api_category"] = api_cats
    out_df["api_confidence"] = api_confs
    out_df["api_reason"] = api_reasons
    out_df["validation_status"] = val_statuses
    out_df["matches_true_category"] = out_df["api_category"] == out_df["true_category"]

    out_df.to_csv(OUTPUT_CSV, index=False, lineterminator="\n")

    valid_mask = out_df["api_category"] != "UNLABELED"
    matched = int(out_df["matches_true_category"].sum())
    report = {
        "total_mislabeled_input": total,
        "successfully_relabeled": int(valid_mask.sum()),
        "failed_to_label": int((~valid_mask).sum()),
        "matches_true_category_count": matched,
        "matches_true_category_pct": round(matched / total * 100, 2),
        "mean_api_confidence": round(float(out_df.loc[valid_mask, "api_confidence"].mean()), 4),
        "validation_status_counts": out_df["validation_status"].value_counts().to_dict(),
        "api_category_counts": out_df["api_category"].value_counts().to_dict(),
        "model_used": model,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== RE-LABELING COMPLETE ===")
    print(json.dumps(report, indent=2))
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
