import csv
import os
import xml.etree.ElementTree as ET
import feedparser
import requests
from tqdm import tqdm
from utils import NON_ENGLISH_PATH, clean_url

def fetch_rss_urls(rss_list, user_agent):
    urls = []
    headers = {"User-Agent": user_agent}
    for item in tqdm(rss_list, desc="RSS Feeds"):
        source = item.get("source", "Unknown")
        url = item.get("url", "")
        if not url:
            continue
        try:
            r = requests.get(url, headers=headers, timeout=(5, 10))
            if r.status_code != 200:
                continue
            feed = feedparser.parse(r.content)
            for entry in feed.entries:
                link = entry.get("link", "")
                if link:
                    u = clean_url(link)
                    if not NON_ENGLISH_PATH.search(u):
                        urls.append({"Source": source, "Origin": u})
        except Exception:
            pass
    return urls

def fetch_sitemap_urls(sitemap_list, per_limit, user_agent):
    urls = []
    headers = {"User-Agent": user_agent}
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    def walk(sm_url, source, bucket, depth=0):
        if depth > 2 or len(bucket) >= per_limit:
            return
        try:
            r = requests.get(sm_url, headers=headers, timeout=(5, 12))
            if r.status_code != 200:
                return
            root = ET.fromstring(r.content)
            subs = root.findall(".//s:sitemap/s:loc", ns)
            if subs:
                for loc in subs:
                    if len(bucket) >= per_limit:
                        break
                    if loc.text:
                        walk(loc.text.strip(), source, bucket, depth + 1)
                return
            for loc in root.findall(".//s:url/s:loc", ns):
                if len(bucket) >= per_limit:
                    break
                if loc.text:
                    u = clean_url(loc.text)
                    if not NON_ENGLISH_PATH.search(u):
                        bucket.append({"Source": source, "Origin": u})
        except Exception:
            pass
    for item in tqdm(sitemap_list, desc="Sitemaps"):
        source = item.get("source", "Unknown")
        url = item.get("url", "")
        if not url:
            continue
        bucket = []
        walk(url, source, bucket)
        urls.extend(bucket)
    return urls

def collect_urls(cfg, queue_csv):
    ua = cfg.get("user_agent", "Mozilla/5.0")
    per_limit = int(cfg.get("per_sitemap_limit", 25000))
    rss_urls = fetch_rss_urls(cfg.get("rss_feeds", []), ua)
    sitemap_urls = fetch_sitemap_urls(cfg.get("sitemaps", []), per_limit, ua)
    raw = rss_urls + sitemap_urls
    seen = set()
    unique = []
    for item in raw:
        u = item["Origin"]
        if u and u not in seen:
            seen.add(u)
            unique.append(item)
    os.makedirs(os.path.dirname(queue_csv), exist_ok=True)
    with open(queue_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Source", "Origin"])
        writer.writeheader()
        writer.writerows(unique)
    stats = {
        "rss_urls": len(rss_urls),
        "sitemap_urls": len(sitemap_urls),
        "unique_urls": len(unique),
    }
    return unique, stats
