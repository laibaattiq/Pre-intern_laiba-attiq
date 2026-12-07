"""Task 9: FLAML AutoML Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from flaml import AutoML
from sklearn.metrics import accuracy_score, f1_score

CACHE_PATH = Path(r"C:\Users\User\.gemini\antigravity\brain\552afd27-944a-43e3-9bcb-4e7daba6365e\scratch\tfidf_svd80_cache.npz")
OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    data = np.load(CACHE_PATH, allow_pickle=True)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    estimators = ["lrl2", "lrl1", "rf", "extra_tree", "kneighbor", "xgboost"]
    per_estimator = []
    for est in estimators:
        t_est = time.time()
        try:
            automl = AutoML()
            automl.fit(
                X_train=X_train,
                y_train=y_train.astype(np.int64),
                task="classification",
                metric="accuracy",
                estimator_list=[est],
                time_budget=25,
                eval_method="holdout",
                seed=42,
                verbose=0,
            )
            preds = automl.predict(X_test)
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="macro"))
            per_estimator.append({
                "estimator": est,
                "best_config": automl.best_config,
                "test_accuracy": round(acc, 4),
                "test_accuracy_pct": round(acc * 100, 2),
                "test_macro_f1": round(f1, 4),
                "elapsed_seconds": round(time.time() - t_est, 2),
            })
            print(f"FLAML [{est}]: {round(acc * 100, 2)}%", flush=True)
        except Exception as exc:
            print(f"FLAML [{est}] skipped: {exc}", flush=True)

    summary = {
        "task": "Task 9 — FLAML AutoML (TF-IDF SVD-80)",
        "library": "flaml",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "models": per_estimator,
        "best_model": max(per_estimator, key=lambda x: x["test_accuracy_pct"]),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "flaml_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FLAML Done:", summary["best_model"], flush=True)


if __name__ == "__main__":
    main()
