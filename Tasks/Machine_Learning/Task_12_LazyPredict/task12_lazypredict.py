"""Task 12: LazyPredict Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from lazypredict.Supervised import LazyClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split

CACHE_PATH = Path(r"C:\Users\User\.gemini\antigravity\brain\552afd27-944a-43e3-9bcb-4e7daba6365e\scratch\tfidf_svd80_cache.npz")
OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    data = np.load(CACHE_PATH, allow_pickle=True)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    X_tr_sub, _, y_tr_sub, _ = train_test_split(
        X_train, y_train, train_size=15000, stratify=y_train, random_state=42
    )

    clf = LazyClassifier(
        verbose=0,
        ignore_warnings=True,
        predictions=False,
        classifiers=[
            LogisticRegression,
            LinearSVC,
            RidgeClassifier,
            KNeighborsClassifier,
            DecisionTreeClassifier,
            RandomForestClassifier,
            ExtraTreesClassifier,
        ],
    )
    models_df, _ = clf.fit(X_tr_sub, X_test, y_tr_sub, y_test)
    models_df = models_df.reset_index().rename(columns={"index": "Model"})
    models_df.to_csv(OUT_DIR / "lazypredict_leaderboard.csv", index=False)

    records = models_df.to_dict(orient="records")
    summary = {
        "task": "Task 12 — LazyPredict (TF-IDF SVD-80)",
        "library": "lazypredict",
        "train_samples_used": 15000,
        "test_samples": int(len(X_test)),
        "leaderboard": records,
        "best_model": records[0] if records else None,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "lazypredict_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("LazyPredict Done:", summary["best_model"], flush=True)


if __name__ == "__main__":
    main()
