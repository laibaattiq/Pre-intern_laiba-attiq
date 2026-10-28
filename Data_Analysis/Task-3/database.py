import os
import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL .env file mein set nahi hai."
    )

pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=2,
    max_size=25,
    kwargs={"row_factory": dict_row},
    open=False,
)


def initialize_database():
    if pool.closed:
        pool.open(wait=True)

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS articles (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    article_id TEXT,
                    source TEXT,
                    url TEXT NOT NULL UNIQUE,
                    title TEXT,
                    description TEXT,
                    author TEXT,
                    published_at TIMESTAMPTZ,
                    timezone TEXT NOT NULL DEFAULT 'UTC',
                    scraped_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)

            # Existing articles table ko naye fields ke saath compatible banana.
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS article_id TEXT")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS source TEXT")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS timezone TEXT DEFAULT 'UTC'")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS title TEXT")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS description TEXT")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS author TEXT")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ")
            cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS scraped_at TIMESTAMPTZ DEFAULT NOW()")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS crawl_queue (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    url TEXT NOT NULL UNIQUE,
                    source TEXT,
                    title TEXT,
                    author TEXT,
                    description TEXT,
                    published_at TIMESTAMPTZ,
                    timezone TEXT NOT NULL DEFAULT 'UTC',
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    discovered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)

            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS source TEXT")
            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS title TEXT")
            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS author TEXT")
            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS description TEXT")
            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ")
            cur.execute("ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS timezone TEXT DEFAULT 'UTC'")

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_queue_status_id
                ON crawl_queue (status, id)
            """)
        conn.commit()

    print("Database initialized successfully!")


def _normalize_timestamp(value):
    if not value:
        return None
    if isinstance(value, datetime):
        result = value
    else:
        raw = str(value).strip()
        try:
            result = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            try:
                result = parsedate_to_datetime(raw)
            except (ValueError, TypeError, OverflowError):
                return None
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result


def _article_values(row):
    url = row.get("url", "")
    article_id = row.get("article_id") or hashlib.sha256(
        str(url).encode("utf-8")
    ).hexdigest()

    return {
        "article_id": article_id,
        "source": row.get("source") or None,
        "url": url,
        "title": row.get("title") or None,
        "description": row.get("description") or None,
        "author": row.get("author") or None,
        "published_at": _normalize_timestamp(row.get("published_at")),
        "timezone": row.get("timezone") or "UTC",
        "scraped_at": row.get("scraped_at") or None,
    }


def import_articles(records, batch_size=1000):
    """Import existing CSV rows into PostgreSQL without replacing existing URLs."""
    if not records:
        return 0

    query = """
        INSERT INTO articles (
            article_id, source, url, title, description, author,
            published_at, timezone, scraped_at
        )
        VALUES (
            %(article_id)s, %(source)s, %(url)s, %(title)s, %(description)s,
            %(author)s, %(published_at)s, %(timezone)s,
            COALESCE(%(scraped_at)s::timestamptz, NOW())
        )
        ON CONFLICT (url) DO NOTHING
    """

    total_added = 0
    with pool.connection() as conn:
        with conn.cursor() as cur:
            for start in range(0, len(records), batch_size):
                batch = [_article_values(row) for row in records[start:start + batch_size]]
                cur.executemany(query, batch)
                if cur.rowcount and cur.rowcount > 0:
                    total_added += cur.rowcount
        conn.commit()

    return total_added


def save_dataset_batch(records):
    """Save newly discovered RSS articles directly into articles table."""
    if not records:
        return 0

    query = """
        INSERT INTO articles (
            article_id, source, url, title, description, author,
            published_at, timezone, scraped_at
        )
        VALUES (
            %(article_id)s, %(source)s, %(url)s, %(title)s, %(description)s,
            %(author)s, %(published_at)s, %(timezone)s,
            COALESCE(%(scraped_at)s::timestamptz, NOW())
        )
        ON CONFLICT (url) DO UPDATE SET
            article_id = COALESCE(EXCLUDED.article_id, articles.article_id),
            source = COALESCE(EXCLUDED.source, articles.source),
            title = COALESCE(EXCLUDED.title, articles.title),
            description = COALESCE(EXCLUDED.description, articles.description),
            author = COALESCE(EXCLUDED.author, articles.author),
            published_at = COALESCE(EXCLUDED.published_at, articles.published_at),
            timezone = COALESCE(EXCLUDED.timezone, articles.timezone),
            scraped_at = NOW()
    """

    rows = [_article_values(row) for row in records]
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, rows)
        conn.commit()

    return len(rows)


def get_all_article_urls():
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT url FROM articles")
            return {row["url"] for row in cur.fetchall() if row["url"]}


def get_article_count():
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM articles")
            result = cur.fetchone()
    return result["total"]


# These queue functions remain available for the other scraper workflow.
def add_urls(urls):
    if not urls:
        return 0

    normalized = []
    for item in urls:
        if len(item) == 5:
            url, title, author, description, published_at = item
            source = None
            timezone_value = "UTC"
        elif len(item) == 6:
            url, source, title, author, description, published_at = item
            timezone_value = "UTC"
        else:
            raise ValueError("Each URL row must contain 5 or 6 values.")

        normalized.append((
            url, source, title, author, description, published_at, timezone_value
        ))

    query = """
        INSERT INTO crawl_queue (
            url, source, title, author, description, published_at, timezone
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (url) DO NOTHING
    """

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, normalized)
            added = cur.rowcount
        conn.commit()

    return max(added, 0)


def get_pending_urls(batch_size=100):
    query = """
        WITH selected AS (
            SELECT id
            FROM crawl_queue
            WHERE status = 'pending'
            ORDER BY id
            LIMIT %s
            FOR UPDATE SKIP LOCKED
        )
        UPDATE crawl_queue AS q
        SET status = 'processing', attempts = q.attempts + 1
        FROM selected
        WHERE q.id = selected.id
        RETURNING q.id, q.url, q.source, q.title, q.author,
                  q.description, q.published_at, q.timezone
    """
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (batch_size,))
            rows = cur.fetchall()
        conn.commit()
    return rows


def save_articles_batch(records):
    """Save queue-based scraper records in one database transaction."""
    if not records:
        return 0

    articles = []
    queue_ids = []

    for item in records:
        article = dict(item["article"])
        queue_ids.append(item["queue_id"])
        article.setdefault("source", item.get("source"))
        article.setdefault("timezone", "UTC")
        articles.append(_article_values(article))

    query = """
        INSERT INTO articles (
            article_id, source, url, title, description, author,
            published_at, timezone, scraped_at
        )
        VALUES (
            %(article_id)s, %(source)s, %(url)s, %(title)s, %(description)s,
            %(author)s, %(published_at)s, %(timezone)s, NOW()
        )
        ON CONFLICT (url) DO UPDATE SET
            article_id = COALESCE(EXCLUDED.article_id, articles.article_id),
            source = COALESCE(EXCLUDED.source, articles.source),
            title = COALESCE(EXCLUDED.title, articles.title),
            description = COALESCE(EXCLUDED.description, articles.description),
            author = COALESCE(EXCLUDED.author, articles.author),
            published_at = COALESCE(EXCLUDED.published_at, articles.published_at),
            timezone = COALESCE(EXCLUDED.timezone, articles.timezone),
            scraped_at = NOW()
    """

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, articles)
            cur.execute("""
                UPDATE crawl_queue
                SET status = 'completed', last_error = NULL
                WHERE id = ANY(%s)
            """, (queue_ids,))
        conn.commit()

    return len(records)


def mark_url_failed(queue_id, error, max_attempts=3):
    query = """
        UPDATE crawl_queue
        SET status = CASE WHEN attempts >= %s THEN 'failed' ELSE 'pending' END,
            last_error = %s
        WHERE id = %s
    """
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (max_attempts, str(error)[:1000], queue_id))
        conn.commit()


def get_queue_stats():
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT status, COUNT(*) AS total
                FROM crawl_queue
                GROUP BY status
                ORDER BY status
            """)
            return cur.fetchall()


def close_database():
    if not pool.closed:
        pool.close()
        print("Database connection pool closed.")
