"""Task 8: AutoGluon TabularPredictor Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

CACHE_PATH = Path(r"C:\Users\User\.gemini\antigravity\brain\552afd27-944a-43e3-9bcb-4e7daba6365e\scratch\tfidf_svd80_cache.npz")
OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    data = np.load(CACHE_PATH, allow_pickle=True)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    classes = data["classes"].tolist()

    X_tr_sub, _, y_tr_sub, _ = train_test_split(
        X_train, y_train, train_size=20000, stratify=y_train, random_state=42
    )
    cols = [f"svd_{i}" for i in range(X_train.shape[1])]
    df_train = pd.DataFrame(X_tr_sub, columns=cols)
    df_train["category"] = [classes[i] for i in y_tr_sub]

    df_test = pd.DataFrame(X_test, columns=cols)
    df_test["category"] = [classes[i] for i in y_test]

    ag_tmp = Path(r"C:\Users\User\.gemini\antigravity\brain\552afd27-944a-43e3-9bcb-4e7daba6365e\scratch\ag_models")
    if ag_tmp.exists():
        shutil.rmtree(ag_tmp, ignore_errors=True)

    predictor = TabularPredictor(label="category", eval_metric="accuracy", path=str(ag_tmp)).fit(
        train_data=df_train,
        time_limit=120,
        presets="medium_quality",
        included_model_types=["LR", "KNN", "RF", "XT", "GBM"],
        verbosity=1,
    )

    lb = predictor.leaderboard(df_test, silent=True)
    lb.to_csv(OUT_DIR / "autogluon_leaderboard.csv", index=False)

    preds = predictor.predict(df_test)
    acc = float(accuracy_score(df_test["category"], preds))
    f1 = float(f1_score(df_test["category"], preds, average="macro"))

    summary = {
        "task": "Task 8 — AutoGluon AutoML (TF-IDF SVD-80)",
        "library": "autogluon.tabular",
        "train_samples_used": 20000,
        "test_samples": int(len(df_test)),
        "best_model": str(predictor.model_best),
        "test_accuracy": round(acc, 4),
        "test_accuracy_pct": round(acc * 100, 2),
        "test_macro_f1": round(f1, 4),
        "leaderboard": lb[["model", "score_test", "score_val", "fit_time"]].to_dict(orient="records"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "autogluon_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(ag_tmp, ignore_errors=True)
    print("AutoGluon Done:", summary["best_model"], summary["test_accuracy_pct"], "%", flush=True)


if __name__ == "__main__":
    main()
