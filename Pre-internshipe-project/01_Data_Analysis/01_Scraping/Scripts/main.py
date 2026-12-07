import argparse
import csv
import os
from datetime import datetime, timezone
from feeds import collect_urls
from request_scraper import run_static_batch
from selenium_scraper import run_selenium_batch
from utils import load_config, load_existing_csv, resolve_path, seen_urls, write_summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "Metadata", "config.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-urls", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    queue_csv = resolve_path(cfg, cfg["urls_queue_csv"])
    output_csv = resolve_path(cfg, cfg["output_csv"])
    summary_json = resolve_path(cfg, cfg["summary_json"])
    target = args.limit if args.limit is not None else int(cfg.get("target_articles", 100000))
    ua = cfg.get("user_agent", "Mozilla/5.0")
    min_title = int(cfg.get("min_title_chars", 10))
    min_words = int(cfg.get("min_content_words", 50))
    load_existing_csv(output_csv)
    if len(seen_urls) >= target:
        return
    url_stats = {"rss_urls": 0, "sitemap_urls": 0, "unique_urls": 0}
    if args.skip_urls and os.path.exists(queue_csv):
        with open(queue_csv, "r", encoding="utf-8", newline="") as f:
            url_items = list(csv.DictReader(f))
        url_stats["unique_urls"] = len(url_items)
    else:
        if args.limit is not None:
            cfg["per_sitemap_limit"] = min(int(cfg.get("per_sitemap_limit", 25000)), max(args.limit * 3, 20))
        url_items, url_stats = collect_urls(cfg, queue_csv)
    if args.limit is not None:
        url_items = url_items[: max(args.limit * 3, 50)]
    pending_items = [it for it in url_items if it["Origin"] not in seen_urls]
    by_source = {}
    for it in pending_items:
        by_source.setdefault(it.get("Source", "Unknown"), []).append(it)
    interleaved = []
    buckets = list(by_source.values())
    idx = 0
    while buckets:
        next_buckets = []
        for b in buckets:
            if idx < len(b):
                interleaved.append(b[idx])
                next_buckets.append(b)
        buckets = next_buckets
        idx += 1
    url_items = interleaved
    remaining = target - len(seen_urls)
    b1_t = cfg.get("batch1_timeout", [4, 8])
    b1_saved, b1_fail = run_static_batch(
        name="Batch 1 (Static)",
        items=url_items,
        csv_path=output_csv,
        timeout=(int(b1_t[0]), int(b1_t[1])),
        workers=int(cfg.get("batch1_workers", 32)),
        delay=float(cfg.get("domain_delay_seconds", 0.2)),
        user_agent=ua,
        min_title=min_title,
        min_words=min_words,
        target_limit=remaining,
    )
    remaining = max(0, target - len(seen_urls))
    b2_saved, b2_fail = 0, []
    if remaining > 0 and b1_fail:
        b2_t = cfg.get("batch2_timeout", [8, 15])
        b2_saved, b2_fail = run_static_batch(
            name="Batch 2 (Retry)",
            items=b1_fail,
            csv_path=output_csv,
            timeout=(int(b2_t[0]), int(b2_t[1])),
            workers=int(cfg.get("batch2_workers", 12)),
            delay=float(cfg.get("batch2_delay_seconds", 0.5)),
            user_agent=ua,
            min_title=min_title,
            min_words=min_words,
            target_limit=remaining,
        )
    remaining = max(0, target - len(seen_urls))
    b3_saved, b3_fail = 0, []
    if remaining > 0 and b2_fail:
        b3_saved, b3_fail = run_selenium_batch(
            items=b2_fail,
            csv_path=output_csv,
            timeout=int(cfg.get("selenium_timeout", 20)),
            delay=float(cfg.get("selenium_delay_seconds", 1.0)),
            user_agent=ua,
            min_title=min_title,
            min_words=min_words,
            target_limit=remaining,
        )
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_articles": target,
        "rss_urls_collected": url_stats["rss_urls"],
        "sitemap_urls_collected": url_stats["sitemap_urls"],
        "total_unique_urls_queued": url_stats["unique_urls"],
        "batch1_saved": b1_saved,
        "batch2_saved": b2_saved,
        "batch3_selenium_saved": b3_saved,
        "permanently_failed": len(b3_fail),
        "total_valid_articles": len(seen_urls),
    }
    write_summary(summary, summary_json)

if __name__ == "__main__":
    main()
