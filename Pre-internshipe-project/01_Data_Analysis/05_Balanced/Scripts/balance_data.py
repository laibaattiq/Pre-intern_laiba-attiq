from pathlib import Path
import json
import pandas as pd

INPUT_CSV = Path("../../03_Data_Validation/Results/validated_news.csv")
OUT_CSV = Path("../Results/balanced_100k_news.csv")
OUT_JSON = Path("../Metadata/balanced_summary.json")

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

df = pd.read_csv(INPUT_CSV, dtype=str)
df["category"] = df["source"].map(SOURCE_TO_CAT)
df = df[df["category"].notna()].copy()

balanced_parts = []
for cat in ["Energy", "Health", "Politics", "Sports", "Technology"]:
    part = df[df["category"] == cat].sample(n=20000, random_state=42)
    balanced_parts.append(part)

balanced_df = pd.concat(balanced_parts, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
balanced_df.to_csv(OUT_CSV, index=False, encoding="utf-8")

summary = {
    "total_rows": int(len(balanced_df)),
    "per_category": {str(k): int(v) for k, v in balanced_df["category"].value_counts().items()},
    "source_file": str(INPUT_CSV),
}
OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Balanced dataset saved:", len(balanced_df))
