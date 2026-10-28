
# ============================================================
# GOLDEN DATASET PREPROCESSING PIPELINE
# ============================================================
# Is code mein dono input CSV files process hongi.
# Pandas aur NumPy data cleaning aur validation ke liye use honge.
# Dono files ka data aik hi golden_dataset.csv mein save hoga.
# Original input files bilkul change nahi hongi.
# ============================================================

import pandas as pd
import numpy as np

import re
import html
import hashlib
import logging
import unicodedata

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"C:\Users\User\OneDrive\Desktop\data preprocessing"
)

INPUT_DIR = BASE_DIR / "Output"

ARTICLES_FILE = INPUT_DIR / "articles_100k_dataset.csv"
SUMMARY_FILE = INPUT_DIR / "source_summary.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "Data Preprocessing"
    / "Cleaned_Data"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GOLDEN_FILE = OUTPUT_DIR / "golden_dataset.csv"
REPORT_FILE = OUTPUT_DIR / "preprocessing_report.csv"
DUPLICATES_FILE = OUTPUT_DIR / "duplicate_articles.csv"
LOG_FILE = OUTPUT_DIR / "preprocessing.log"

CHUNK_SIZE = 10000


# ============================================================
# 2. LOGGING SETUP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. TEXT CLEANING
# ============================================================

def clean_text(value):
    """
    Text se HTML entities, unnecessary spaces aur
    invalid control characters ko clean karta hai.
    """

    if pd.isna(value):
        return pd.NA

    value = str(value)

    value = html.unescape(value)

    # HTML tags remove karein.
    value = re.sub(
        r"<[^>]+>",
        " ",
        value
    )

    # Unicode characters standardize karein.
    value = unicodedata.normalize(
        "NFC",
        value
    )

    # Control characters remove karein.
    value = "".join(
        char
        for char in value
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )

    # Multiple spaces aur line breaks normalize karein.
    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip()

    if not value:
        return pd.NA

    # Common placeholder values ko missing samjhein.
    if value.casefold() in {
        "nan",
        "none",
        "null",
        "n/a",
        "na",
        "nat"
    }:
        return pd.NA

    return value


# ============================================================
# 4. COLUMN NAME STANDARDIZATION
# ============================================================

def standardize_columns(df):
    """
    Column names ko lowercase aur snake_case mein convert karta hai.
    """

    df = df.copy()

    df.columns = [
        re.sub(
            r"_+",
            "_",
            re.sub(
                r"[^a-zA-Z0-9]+",
                "_",
                str(column).strip().lower()
            )
        ).strip("_")
        for column in df.columns
    ]

    # Duplicate column names ko identify karein.
    if df.columns.duplicated().any():
        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate column names found: {duplicates}"
        )

    return df


# ============================================================
# 5. CSV LOADER
# ============================================================

def load_csv(file_path):
    """
    CSV ko safely read karta hai.
    Har column ko pehle text ke taur par read kiya jata hai
    taa-ke IDs aur original values accidentally convert na hon.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file nahi mili: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(
            f"Input file empty hai: {file_path}"
        )

    logger.info("Loading file: %s", file_path.name)

    df = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        on_bad_lines="error"
    )

    df = standardize_columns(df)

    if df.empty:
        raise ValueError(
            f"CSV mein koi data record nahi: {file_path.name}"
        )

    logger.info(
        "%s loaded: %s rows, %s columns",
        file_path.name,
        len(df),
        len(df.columns)
    )

    return df


# ============================================================
# 6. DATETIME STANDARDIZATION
# ============================================================

def normalize_datetime(value):
    """
    Valid dates ko UTC ISO 8601 format mein convert karta hai.
    Invalid ya missing dates ko fabricate nahi karta.
    """

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if not value:
        return pd.NA

    try:
        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
            format="mixed"
        )

        if pd.isna(parsed):
            return pd.NA

        return parsed.isoformat()

    except (ValueError, TypeError, OverflowError):
        return pd.NA


# ============================================================
# 7. URL VALIDATION
# ============================================================

def normalize_url(value):
    """
    HTTP/HTTPS URL validate karta hai.
    Hostname aur scheme normalize karta hai.
    URL ka case-sensitive path change nahi karta.
    """

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if not value:
        return pd.NA

    try:
        parts = urlsplit(value)

        scheme = parts.scheme.lower()

        if scheme not in {"http", "https"}:
            return pd.NA

        if not parts.hostname:
            return pd.NA

        hostname = parts.hostname.lower()

        # Port ko preserve karein, agar valid ho.
        port = parts.port

        if port is not None:
            if not (
                (scheme == "http" and port == 80)
                or
                (scheme == "https" and port == 443)
            ):
                hostname = f"{hostname}:{port}"

        # User information ko URL mein preserve karein.
        if parts.username or parts.password:
            return pd.NA

        # Fragment remove karein; path aur query preserve karein.
        normalized = urlunsplit(
            (
                scheme,
                hostname,
                parts.path,
                parts.query,
                ""
            )
        )

        return normalized

    except (ValueError, TypeError):
        return pd.NA


# ============================================================
# 8. STABLE RECORD ID
# ============================================================

def create_record_id(record_type, *values):
    """
    Record ki stable ID generate karta hai.
    Same record ka fingerprint dobara run par consistent rahega.
    """

    content = "|".join(
        "" if pd.isna(value) else str(value)
        for value in values
    )

    raw = f"{record_type}|{content}"

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# 9. SOURCE SUMMARY CLEANING
# ============================================================

def clean_source_summary(df):
    """
    Source summary ko articles se alag rules ke saath clean karta hai.
    """

    df = df.copy()

    # Text fields clean karein.
    for column in df.columns:
        df[column] = df[column].map(clean_text)

    # URL columns.
    for column in ["feed_url"]:
        if column in df.columns:
            df[column] = df[column].map(normalize_url)

    # Date columns ko UTC mein convert karein.
    for column in ["checked_at"]:
        if column in df.columns:
            df[column] = df[column].map(normalize_datetime)

    # Numerical column.
    if "article_count" in df.columns:

        original_count = df["article_count"].copy()

        numeric_count = pd.to_numeric(
            original_count,
            errors="coerce"
        )

        # Negative counts valid nahi hain.
        numeric_count = numeric_count.where(
            numeric_count >= 0,
            np.nan
        )

        df["article_count"] = numeric_count

    # Status values standardize karein.
    if "status" in df.columns:

        df["status"] = df["status"].map(
            lambda value: (
                value.lower()
                if pd.notna(value)
                else pd.NA
            )
        )

    # Record type add karein.
    df["record_type"] = "source_summary"

    return df


# ============================================================
# 10. ARTICLE DATA CLEANING
# ============================================================

def clean_articles(df):
    """
    Article records ko clean aur validate karta hai.
    """

    df = df.copy()

    # Text fields clean karein.
    text_columns = [
        "source",
        "title",
        "description",
        "author",
        "timezone"
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].map(clean_text)

    # Article URLs normalize karein.
    if "url" in df.columns:
        df["url"] = df["url"].map(normalize_url)

    # Dates ko standardize karein.
    for column in ["published_at", "scraped_at"]:
        if column in df.columns:
            df[column] = df[column].map(normalize_datetime)

    # Article ID ko clean karein.
    if "article_id" in df.columns:
        df["article_id"] = df["article_id"].map(clean_text)

    df["record_type"] = "article"

    return df


# ============================================================
# 11. SOURCE FILES LOAD KARNA
# ============================================================

logger.info("=" * 60)
logger.info("GOLDEN DATASET PREPROCESSING STARTED")
logger.info("=" * 60)

articles = load_csv(ARTICLES_FILE)
source_summary = load_csv(SUMMARY_FILE)

original_article_count = len(articles)
original_summary_count = len(source_summary)

logger.info(
    "Original article records: %s",
    original_article_count
)

logger.info(
    "Original source-summary records: %s",
    original_summary_count
)


# ============================================================
# 12. DONO FILES CLEAN KARNA
# ============================================================

articles = clean_articles(articles)

source_summary = clean_source_summary(
    source_summary
)


# ============================================================
# 13. COMMON SCHEMA BANANA
# ============================================================

# Dono files ke tamam columns ko preserve karein.
all_columns = list(
    dict.fromkeys(
        list(articles.columns)
        + list(source_summary.columns)
    )
)

articles = articles.reindex(
    columns=all_columns
)

source_summary = source_summary.reindex(
    columns=all_columns
)

# Dono datasets combine karein.
golden = pd.concat(
    [
        articles,
        source_summary
    ],
    ignore_index=True
)

logger.info(
    "Combined dataset records: %s",
    len(golden)
)


# ============================================================
# 14. EMPTY STRINGS AUR MISSING VALUES
# ============================================================

# Empty strings ko missing values mein convert karein.
for column in golden.columns:

    if golden[column].dtype == "object":

        golden[column] = golden[column].replace(
            r"^\s*$",
            pd.NA,
            regex=True
        )

# Pandas aur NumPy missing values ko consistent rakhein.
golden = golden.replace(
    {
        np.nan: pd.NA
    }
)


# ============================================================
# 15. EXACT DUPLICATE DETECTION
# ============================================================

# Duplicate records ko remove karne ke bajaye flag karein.
golden["exact_duplicate"] = golden.duplicated(
    subset=[
        column
        for column in golden.columns
        if column not in {
            "exact_duplicate",
            "duplicate_url",
            "record_id",
            "quality_score",
            "quality_status"
        }
    ],
    keep="first"
)

# Duplicate article URLs detect karein.
golden["duplicate_url"] = False

if "record_type" in golden.columns and "url" in golden.columns:

    article_mask = golden["record_type"].eq("article")

    valid_url_mask = golden["url"].notna()

    duplicate_mask = (
        article_mask
        & valid_url_mask
        & golden.loc[:, "url"].duplicated(keep="first")
    )

    golden.loc[
        duplicate_mask,
        "duplicate_url"
    ] = True


# ============================================================
# 16. RECORD ID GENERATION
# ============================================================

def generate_id_for_row(row):
    """
    Har record ke liye stable ID generate karta hai.
    Existing article_id ko original data ke taur par preserve karte hain.
    """

    record_type = row.get(
        "record_type",
        "unknown"
    )

    if record_type == "article":

        return create_record_id(
            "article",
            row.get("url"),
            row.get("title"),
            row.get("source")
        )

    return create_record_id(
        "source_summary",
        row.get("feed_url"),
        row.get("feed_name"),
        row.get("checked_at")
    )


golden["record_id"] = golden.apply(
    generate_id_for_row,
    axis=1
)


# ============================================================
# 17. DATA QUALITY SCORE
# ============================================================

def calculate_quality(row):
    """
    Record ke type ke mutabiq quality score calculate karta hai.
    Score missing fields aur validation issues par based hai.
    """

    score = 100
    record_type = row.get("record_type")

    if record_type == "article":

        # Article ke important fields.
        required_fields = [
            "title",
            "url",
            "source"
        ]

        for field in required_fields:
            if field not in row.index or pd.isna(row[field]):
                score -= 25

        if "published_at" in row.index:
            if pd.isna(row["published_at"]):
                score -= 10

        if "description" in row.index:
            if pd.isna(row["description"]):
                score -= 5

        if bool(row.get("duplicate_url", False)):
            score -= 15

        if bool(row.get("exact_duplicate", False)):
            score -= 15

    elif record_type == "source_summary":

        required_fields = [
            "feed_name",
            "feed_url",
            "status"
        ]

        for field in required_fields:
            if field not in row.index or pd.isna(row[field]):
                score -= 25

        if "article_count" in row.index:

            count = row["article_count"]

            if pd.isna(count):
                score -= 10

            elif count < 0:
                score -= 20

        if bool(row.get("exact_duplicate", False)):
            score -= 15

    return max(0, min(100, score))


golden["quality_score"] = golden.apply(
    calculate_quality,
    axis=1
)


# ============================================================
# 18. QUALITY STATUS
# ============================================================

def assign_quality_status(row):
    """
    Records ko quality ke mutabiq classify karta hai.
    Records ko silently delete nahi karta.
    """

    score = row["quality_score"]

    if bool(row.get("exact_duplicate", False)):
        return "review_duplicate"

    if bool(row.get("duplicate_url", False)):
        return "review_duplicate_url"

    if score >= 85:
        return "golden"

    if score >= 60:
        return "review"

    return "low_quality_review"


golden["quality_status"] = golden.apply(
    assign_quality_status,
    axis=1
)


# ============================================================
# 19. MISSING VALUES REPORT
# ============================================================

missing_report = pd.DataFrame(
    {
        "column": golden.columns,
        "missing_count": [
            int(golden[column].isna().sum())
            for column in golden.columns
        ],
        "missing_percentage": [
            round(
                golden[column].isna().mean() * 100,
                2
            )
            for column in golden.columns
        ]
    }
)


# ============================================================
# 20. DUPLICATES AUDIT FILE
# ============================================================

duplicate_records = golden[
    golden["exact_duplicate"]
    | golden["duplicate_url"]
].copy()

duplicate_records.to_csv(
    DUPLICATES_FILE,
    index=False,
    encoding="utf-8-sig"
)

logger.info(
    "Duplicate records flagged: %s",
    len(duplicate_records)
)


# ============================================================
# 21. FINAL GOLDEN DATASET
# ============================================================

# Final data mein tamam article aur source-summary records rahenge.
# Quality status batayega ke record golden hai ya review required hai.

golden.to_csv(
    GOLDEN_FILE,
    index=False,
    encoding="utf-8-sig",
    na_rep=""
)

logger.info(
    "Golden dataset saved: %s",
    GOLDEN_FILE
)


# ============================================================
# 22. PREPROCESSING REPORT
# ============================================================

report_rows = [
    {
        "metric": "original_article_records",
        "value": original_article_count
    },
    {
        "metric": "original_source_summary_records",
        "value": original_summary_count
    },
    {
        "metric": "total_combined_records",
        "value": len(golden)
    },
    {
        "metric": "golden_records",
        "value": int(
            golden["quality_status"].eq("golden").sum()
        )
    },
    {
        "metric": "review_records",
        "value": int(
            golden["quality_status"].eq("review").sum()
        )
    },
    {
        "metric": "duplicate_records",
        "value": len(duplicate_records)
    },
    {
        "metric": "article_records",
        "value": int(
            golden["record_type"].eq("article").sum()
        )
    },
    {
        "metric": "source_summary_records",
        "value": int(
            golden["record_type"].eq("source_summary").sum()
        )
    },
    {
        "metric": "average_quality_score",
        "value": round(
            float(golden["quality_score"].mean()),
            2
        ) if not golden.empty else 0
    }
]

summary_report = pd.DataFrame(
    report_rows
)

missing_report["report_type"] = "missing_values"

summary_report["report_type"] = "summary"

final_report = pd.concat(
    [
        summary_report,
        missing_report.rename(
            columns={
                "column": "metric",
                "missing_count": "value",
                "missing_percentage": "percentage"
            }
        )
    ],
    ignore_index=True,
    sort=False
)

final_report.to_csv(
    REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 23. FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("GOLDEN DATASET PREPROCESSING COMPLETED")
print("=" * 65)

print(f"Original article records : {original_article_count:,}")
print(f"Source summary records   : {original_summary_count:,}")
print(f"Total combined records   : {len(golden):,}")

print(
    "Golden records           :",
    int(golden["quality_status"].eq("golden").sum())
)

print(
    "Records needing review   :",
    int(
        golden["quality_status"].ne("golden").sum()
    )
)

print(
    "Duplicate records        :",
    len(duplicate_records)
)

print(
    "Average quality score    :",
    round(float(golden["quality_score"].mean()), 2)
)

print("\nMain output:")
print(GOLDEN_FILE)

print("\nQuality report:")
print(REPORT_FILE)

print("\nDuplicate audit:")
print(DUPLICATES_FILE)

print("\nLog file:")
print(LOG_FILE)

print("\n" + "=" * 65)

