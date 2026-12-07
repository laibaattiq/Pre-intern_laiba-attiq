import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from urllib.parse import urlparse, urlunparse

csv.field_size_limit(min(sys.maxsize, 10_000_000))

CSV_COLUMNS = [
    "Origin",
    "domain",
    "Source",
    "Title",
    "Author",
    "Description",
    "Content",
    "Time",
    "scraped_date_time",
]
BAD_WORDS = re.compile(
    r"(enable javascript|access denied|404 not found|page not found|subscribe to continue|captcha|verify you are human)",
    re.IGNORECASE,
)
NON_ENGLISH_PATH = re.compile(
    r"/(mundo|arabic|urdu|hindi|zhongwen|russian|turkce|persian|afrique|indonesia|vietnamese|portuguese|japanese|korean|french|spanish|german)/",
    re.IGNORECASE,
)
ENGLISH_WORDS = {"the", "and", "is", "in", "to", "of", "for", "that", "with", "on", "as", "by", "at", "from", "are", "was", "it", "this"}

lock = threading.Lock()
last_domain_hit = {}
seen_urls = set()
seen_titles = set()
seen_contents = set()

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_base_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg

def resolve_path(cfg, rel_path):
    if os.path.isabs(rel_path):
        return rel_path
    return os.path.abspath(os.path.join(cfg["_base_dir"], rel_path))

def clean_url(url):
    p = urlparse(url.strip())
    return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), "", "", ""))

def get_domain(url):
    return urlparse(url).netloc.lower().replace("www.", "", 1)

def make_hash(text):
    clean = re.sub(r"[^a-z0-9]+", "", text.lower())
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()

def is_english(text, check_stopwords=True):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_count = sum(1 for c in letters if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    if ascii_count / len(letters) < 0.90:
        return False
    if not check_stopwords:
        return True
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & ENGLISH_WORDS) >= 3

def wait_for_domain(url, delay=0.2):
    if delay <= 0:
        return
    domain = get_domain(url)
    with lock:
        now = time.monotonic()
        gap = delay - (now - last_domain_hit.get(domain, 0.0))
        if gap > 0:
            time.sleep(gap)
        last_domain_hit[domain] = time.monotonic()

def load_existing_csv(csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Origin"):
                    seen_urls.add(clean_url(row["Origin"]))
                if row.get("Title"):
                    seen_titles.add(make_hash(row["Title"]))
                if row.get("Content"):
                    seen_contents.add(make_hash(row["Content"]))

def save_article_if_valid(row, csv_path, min_title=10, min_words=50):
    url = clean_url(row.get("Origin", ""))
    title = re.sub(r"\s+", " ", row.get("Title", "")).strip()
    content = re.sub(r"\s+", " ", row.get("Content", "")).strip()
    if not url.startswith(("http://", "https://")) or not row.get("domain"):
        return False
    if NON_ENGLISH_PATH.search(url):
        return False
    if len(title) < min_title or len(content.split()) < min_words:
        return False
    if BAD_WORDS.search(content[:500]):
        return False
    if not is_english(title, check_stopwords=False) or not is_english(content, check_stopwords=True):
        return False
    row["Origin"] = url
    row["Title"] = title
    row["Content"] = content
    row["Description"] = re.sub(r"\s+", " ", row.get("Description", "")).strip()
    row["Author"] = re.sub(r"\s+", " ", row.get("Author", "")).strip()
    t_hash = make_hash(title)
    c_hash = make_hash(content)
    with lock:
        if url in seen_urls or t_hash in seen_titles or c_hash in seen_contents:
            return False
        seen_urls.add(url)
        seen_titles.add(t_hash)
        seen_contents.add(c_hash)
        is_new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
            f.flush()
    return True

def write_summary(summary, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
