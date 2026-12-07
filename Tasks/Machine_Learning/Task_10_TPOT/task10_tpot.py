"""Task 10: TPOT AutoML Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tpot import TPOTClassifier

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

    config_dict = {
        "sklearn.linear_model.LogisticRegression": {
            "C": [0.1, 1.0, 5.0, 10.0],
            "max_iter": [300],
        },
        "sklearn.svm.LinearSVC": {
            "C": [0.1, 0.5, 1.0, 5.0],
        },
        "sklearn.neighbors.KNeighborsClassifier": {
            "n_neighbors": [5, 11, 15],
        },
        "sklearn.tree.DecisionTreeClassifier": {
            "max_depth": [10, 18, 25],
            "min_samples_leaf": [5, 10],
        },
        "sklearn.ensemble.RandomForestClassifier": {
            "n_estimators": [100],
            "max_depth": [20, 28],
        },
    }

    tpot = TPOTClassifier(
        generations=2,
        population_size=12,
        cv=3,
        scoring="accuracy",
        config_dict=config_dict,
        max_time_mins=2,
        n_jobs=-1,
        random_state=42,
        verbosity=1,
    )
    tpot.fit(X_tr_sub, y_tr_sub)
    preds = tpot.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))

    tpot.export(str(OUT_DIR / "tpot_best_pipeline.py"))

    evaluated = []
    for pipe_name, info in list(tpot.evaluated_individuals_.items())[:15]:
        evaluated.append({
            "pipeline": pipe_name,
            "cv_accuracy": round(float(info.get("internal_cv_score", 0.0)), 4),
        })

    summary = {
        "task": "Task 10 — TPOT AutoML (TF-IDF SVD-80)",
        "library": "tpot",
        "train_samples_used": 15000,
        "test_samples": int(len(X_test)),
        "best_pipeline": str(tpot.fitted_pipeline_),
        "test_accuracy": round(acc, 4),
        "test_accuracy_pct": round(acc * 100, 2),
        "test_macro_f1": round(f1, 4),
        "evaluated_pipelines_sample": evaluated,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "tpot_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TPOT Done:", summary["test_accuracy_pct"], "%", flush=True)


if __name__ == "__main__":
    main()
