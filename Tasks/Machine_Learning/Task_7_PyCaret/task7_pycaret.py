"""Task 7: PyCaret AutoML Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pycaret.classification import compare_models, predict_model, pull, setup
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

    setup(
        data=df_train,
        target="category",
        session_id=42,
        fold=3,
        verbose=False,
        html=False,
        n_jobs=-1,
    )
    top_models = compare_models(
        include=["lr", "ridge", "svm", "knn", "dt", "rf", "lightgbm"],
        sort="Accuracy",
        n_select=7,
        verbose=False,
    )
    lb = pull().reset_index().rename(columns={"index": "model_id"})
    lb.to_csv(OUT_DIR / "pycaret_leaderboard.csv", index=False)

    test_results = []
    for m in top_models:
        preds = predict_model(m, data=df_test, verbose=False)
        acc = float(accuracy_score(df_test["category"], preds["prediction_label"]))
        f1 = float(f1_score(df_test["category"], preds["prediction_label"], average="macro"))
        test_results.append({
            "model": type(m).__name__,
            "test_accuracy": round(acc, 4),
            "test_accuracy_pct": round(acc * 100, 2),
            "test_macro_f1": round(f1, 4),
        })

    summary = {
        "task": "Task 7 — PyCaret AutoML (TF-IDF SVD-80)",
        "library": "pycaret",
        "train_samples_used": 20000,
        "test_samples": int(len(df_test)),
        "cv_leaderboard": lb.to_dict(orient="records"),
        "test_evaluation": test_results,
        "best_model": max(test_results, key=lambda x: x["test_accuracy_pct"]),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "pycaret_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PyCaret Done:", summary["best_model"], flush=True)


if __name__ == "__main__":
    main()
