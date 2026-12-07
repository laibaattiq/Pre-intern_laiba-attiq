

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

PREP_CSV = Path(r"C:\Users\User\OneDrive\Desktop\projecct\Preprocessing\preprocessed_news.csv")
CACHE_CSV = Path(r"C:\Users\User\OneDrive\Desktop\projecct\Preprocessing\recovered_dates.csv")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_tl = threading.local()

def _sess() -> requests.Session:
    if not hasattr(_tl, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _tl.s = s
    return _tl.s

_JSONLD_PUB = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
_JSONLD_MOD = re.compile(r'"dateModified"\s*:\s*"([^"]+)"')
_META_PUB = re.compile(
    r'<meta[^>]+(?:property|name|itemprop)=["\'](?:article:published_time|pubdate|publishdate|parsely-pub-date|sailthru\.date|DC\.date\.issued|datePublished)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)

def extract_date_fast(html: str) -> str | None:
    m = _JSONLD_PUB.search(html)
    if m:
        return m.group(1).strip()
    m = _META_PUB.search(html)
    if m:
        return m.group(1).strip()
    m = _JSONLD_MOD.search(html)
    if m:
        return m.group(1).strip()
    if "<time" in html.lower():
        soup = BeautifulSoup(html, "lxml")
        t = soup.find("time")
        if t:
            val = (t.get("datetime") or t.get_text(strip=True) or "").strip()
            if val:
                return val
    return None

def main() -> None:
    print("Loading preprocessed_news.csv...")
    df = pd.read_csv(PREP_CSV, dtype=str)
    miss_mask = df["published_time_utc"].isna() | (df["published_time_utc"].astype(str).str.strip() == "")
    miss_urls = df.loc[miss_mask, "news_url"].dropna().unique().tolist()
    print(f"Total rows: {len(df)} | Missing published_time_utc: {len(miss_urls)}")

    recovered: dict[str, str] = {}
    rec_lock = threading.Lock()

    def job(url: str) -> None:
        try:
            r = _sess().get(url, timeout=(4, 8))
            if r.status_code == 200 and r.text:
                raw_dt = extract_date_fast(r.text)
                if raw_dt:
                    ts = pd.to_datetime(raw_dt, format="mixed", utc=True, errors="coerce")
                    if pd.notna(ts):
                        with rec_lock:
                            recovered[url] = str(ts)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=40) as ex:
        futs = [ex.submit(job, u) for u in miss_urls]
        for _ in tqdm(as_completed(futs), total=len(futs), desc="Recovering missing dates"):
            pass

    print(f"Recovered valid UTC dates for {len(recovered)} / {len(miss_urls)} URLs!")

    pd.DataFrame(list(recovered.items()), columns=["news_url", "published_time_utc"]).to_csv(CACHE_CSV, index=False)

    # Patch preprocessed_news.csv in-place
    mapped = df["news_url"].map(recovered)
    df.loc[miss_mask & mapped.notna(), "published_time_utc"] = mapped[miss_mask & mapped.notna()]

    tmp_csv = PREP_CSV.with_suffix(".tmp.csv")
    df.to_csv(tmp_csv, index=False, encoding="utf-8")
    os.replace(tmp_csv, PREP_CSV)
    remaining = int((df["published_time_utc"].isna() | (df["published_time_utc"].astype(str).str.strip() == "")).sum())
    print(f"Updated {PREP_CSV}! Remaining missing published_time_utc: {remaining}")

if __name__ == "__main__":
    main()
