import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LABELED_CSV = BASE_DIR / "Results/labeled_100k.csv"
CORRECT_CSV = BASE_DIR / "Results/correctly_labeled.csv"
MISLABELED_CSV = BASE_DIR / "Results/mislabeled_data.csv"
SUMMARY_JSON = BASE_DIR / "Metadata/label_validation_summary.json"

SOURCE_TO_CAT = {
    "Canary Media": "Energy", "RenewEconomy": "Energy", "Carbon Brief": "Energy", "Electrek": "Energy", "OilPrice": "Energy",
    "STAT News": "Health", "Medical News Today": "Health", "Healthline": "Health", "BBC Health": "Health",
    "PolitiFact": "Politics", "Brookings": "Politics", "Prospect": "Politics", "NewRepublic": "Politics",
    "WashingtonMonthly": "Politics", "TheIntercept": "Politics", "CommonDreams": "Politics", "Salon": "Politics",
    "TheNation": "Politics", "Vox": "Politics", "ProPublica": "Politics", "Truthout": "Politics",
    "ClutchPoints": "Sports", "GiveMeSport": "Sports", "SB Nation": "Sports", "Sports Illustrated": "Sports",
    "BBC Sport": "Sports", "Sky Sports": "Sports", "talkSPORT": "Sports", "Yardbarker": "Sports", "Golf.com": "Sports",
    "Wired": "Technology", "TechCrunch": "Technology", "BBC Technology": "Technology",
}

def main():
    df = pd.read_csv(LABELED_CSV, dtype=str).fillna("")
    df["expected_category"] = df["source"].map(SOURCE_TO_CAT)
    pred_col = "api_label" if "api_label" in df.columns else "category"
    valid_mask = df["expected_category"].notna() & (df[pred_col] == df["expected_category"])
    correct_df = df[valid_mask].copy()
    mislabeled_df = df[~valid_mask].copy()
    correct_df.to_csv(CORRECT_CSV, index=False, encoding="utf-8")
    mislabeled_df.to_csv(MISLABELED_CSV, index=False, encoding="utf-8")
    summary = {
        "total_labeled_articles": int(len(df)),
        "correctly_labeled_count": int(len(correct_df)),
        "mislabeled_borderline_count": int(len(mislabeled_df)),
        "agreement_rate_pct": round(len(correct_df) / max(1, len(df)) * 100, 2),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Label validation complete:", summary)

if __name__ == "__main__":
    main()
