"""Clean common scraped website boilerplate from Balanced/balanced_140k_news.csv using fast non-backtracking regex."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BAL_CSV = ROOT / "Balanced/balanced_100k_news.csv"

BOILERPLATE_PATTERNS = [
    re.compile(r"Click Here for 150\+ Global Oil Prices", re.I),
    re.compile(r"Get an Early Peek at the Next TechCrunch Disrupt\s+Disrupt,\s*Startup Battlefield,\s*and more will return next year,\s*and you can be at the front of the line\.?", re.I),
    re.compile(r"Sign up for our waitlist(?:\s+(?:A month with the iPhone Duo has changed how I use my phone|The canceled Tesla Cybertruck[^.!?\n]{0,140}|Anthropic denies that Claude is[^.!?\n]{0,140}|Subscribe for[^.!?\n]{0,140}))?", re.I),
    re.compile(r"A month with the iPhone Duo has changed how I use my phone[^.!?\n]{0,140}\.?", re.I),
    re.compile(r"sign up for our Gear newsletters[^.!?\n]{0,140}\.?", re.I),
    re.compile(r"Subscribe to Electrek on YouTube for exclusive videos[^.!?\n]{0,140}\.?", re.I),
    re.compile(r"subscribe to STAT\+?[^.!?\n]{0,140}\.?", re.I),
    re.compile(r"subscribe to (?:us on Apple Podcasts|the First Opinion Podcast)[^.!?\n]{0,140}\.?", re.I),
    re.compile(r"Read more:\s*https?://\S+", re.I),
    re.compile(r"\bread More tips here\b[^.!?\n]{0,100}\.?", re.I),
]
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    s = str(text or "")
    for pat in BOILERPLATE_PATTERNS:
        s = pat.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def main() -> None:
    t0 = time.time()
    print(f"Loading {BAL_CSV}...")
    df = pd.read_csv(BAL_CSV, dtype=str).fillna("")
    for col in ["description", "content"]:
        if col not in df.columns:
            continue
        orig = df[col].tolist()
        cleaned = [clean_text(x) for x in orig]
        changed = sum(1 for a, b in zip(orig, cleaned) if a != b)
        df[col] = cleaned
        print(f"Cleaned '{col}': {changed} rows modified ({time.time() - t0:.1f}s)")

    df.to_csv(BAL_CSV, index=False, encoding="utf-8")
    print(f"Saved cleaned {BAL_CSV} in {time.time() - t0:.1f}s (rows={len(df)})")


if __name__ == "__main__":
    main()
