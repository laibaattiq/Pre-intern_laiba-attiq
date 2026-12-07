from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tqdm import tqdm
from request_scraper import parse_article
from utils import get_domain, lock, save_article_if_valid, seen_urls, wait_for_domain

def run_selenium_batch(items, csv_path, timeout=20, delay=1.0, user_agent="Mozilla/5.0", min_title=10, min_words=50, target_limit=None):
    if not items:
        return 0, []
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument(f"user-agent={user_agent}")
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(timeout)
    saved = 0
    failed = []
    try:
        for item in tqdm(items, desc="Batch 3 (Selenium)"):
            if target_limit and saved >= target_limit:
                break
            url = item["Origin"]
            source = item["Source"]
            with lock:
                if url in seen_urls:
                    continue
            wait_for_domain(url, delay)
            try:
                driver.get(url)
                if get_domain(driver.current_url) != get_domain(url):
                    continue
                WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.TAG_NAME, "p")))
                row = parse_article(driver.page_source, url, source)
                if row and save_article_if_valid(row, csv_path, min_title, min_words):
                    saved += 1
                else:
                    failed.append(item)
            except Exception:
                failed.append(item)
    finally:
        driver.quit()
    return saved, failed
