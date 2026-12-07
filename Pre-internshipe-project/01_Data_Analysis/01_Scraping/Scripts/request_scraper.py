from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import threading
import requests
import trafilatura
from bs4 import BeautifulSoup
from tqdm import tqdm
from utils import get_domain, lock, save_article_if_valid, seen_urls, wait_for_domain

_thread_local = threading.local()

def _get_session(user_agent):
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": user_agent})
        _thread_local.session = s
    return _thread_local.session

def parse_article(html, url, source):
    soup = BeautifulSoup(html, "html.parser")
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        lang = str(html_tag["lang"]).strip().lower()
        if lang and not lang.startswith("en"):
            return None
    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    desc = ""
    meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", property="og:description")
    if meta_desc and meta_desc.get("content"):
        desc = meta_desc["content"].strip()
    author = ""
    meta_author = soup.find("meta", attrs={"name": "author"})
    if meta_author and meta_author.get("content"):
        author = meta_author["content"].strip()
    pub_time = ""
    meta_time = soup.find("meta", property="article:published_time") or soup.find("time")
    if meta_time:
        pub_time = (meta_time.get("content") or meta_time.get("datetime") or meta_time.get_text(strip=True) or "").strip()
    content = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    if len(content.split()) < 50:
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        content = " ".join(p for p in paragraphs if len(p.split()) >= 5).strip()
    if not content:
        return None
    return {
        "Origin": url,
        "domain": get_domain(url),
        "Source": source,
        "Title": title,
        "Author": author,
        "Description": desc,
        "Content": content,
        "Time": pub_time,
        "scraped_date_time": datetime.now(timezone.utc).isoformat(),
    }

def run_static_batch(name, items, csv_path, timeout, workers, delay, user_agent, min_title=10, min_words=50, target_limit=None):
    if not items:
        return 0, []
    saved = 0
    failed = []
    def job(item):
        url = item["Origin"]
        source = item["Source"]
        with lock:
            if url in seen_urls:
                return "skip", None
        wait_for_domain(url, delay)
        try:
            session = _get_session(user_agent)
            r = session.get(url, timeout=timeout)
            if r.status_code == 200 and r.text:
                if get_domain(r.url) != get_domain(url):
                    return "skip", None
                row = parse_article(r.text, url, source)
                if row and save_article_if_valid(row, csv_path, min_title, min_words):
                    return "ok", None
                return "skip", None
            if r.status_code in (404, 410):
                return "skip", None
        except Exception:
            pass
        return "fail", item
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(job, it) for it in items]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=name):
            status, payload = fut.result()
            if status == "ok":
                saved += 1
                if target_limit and saved >= target_limit:
                    break
            elif status == "fail":
                failed.append(payload)
    return saved, failed
