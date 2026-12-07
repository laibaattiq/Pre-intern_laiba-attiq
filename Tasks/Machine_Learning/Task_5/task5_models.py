"""Task 5: Classical Machine Learning (TF-IDF) — Linear Regression, Logistic Regression, and KNN."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier

AI_ROOT = Path(r"C:\Users\User\OneDrive\Desktop\AI_Project")
OUT_DIR = Path(__file__).resolve().parent


def load_tfidf_data():
    train_df = pd.read_csv(AI_ROOT / "Model_Training/03_Train-Test_Data/train.csv")
    test_df = pd.read_csv(AI_ROOT / "Model_Training/03_Train-Test_Data/test.csv")

    train_text = (
        train_df["source"].fillna("") + " " + train_df["title"].fillna("") + " " + train_df["summary"].fillna("")
    ).tolist()
    test_text = (
        test_df["source"].fillna("") + " " + test_df["title"].fillna("") + " " + test_df["summary"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    classes = sorted(train_df["category"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y_train = train_df["category"].map(c2i).to_numpy()
    y_test = test_df["category"].map(c2i).to_numpy()
    return X_train, X_test, y_train, y_test, classes


def build_report(name: str, features_desc: str, params: dict, y_test, y_pred, classes: list[str], elapsed: float) -> dict:
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True, digits=4)
    acc = float(accuracy_score(y_test, y_pred))
    return {
        "model": name,
        "features": features_desc,
        "train_samples": 80000,
        "test_samples": int(len(y_test)),
        "hyperparameters": params,
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100, 2),
        "macro_precision": round(float(precision_score(y_test, y_pred, average="macro")), 4),
        "macro_recall": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "elapsed_seconds": round(float(elapsed), 2),
        "per_class_metrics": {c: report[c] for c in classes},
        "confusion_matrix": {
            "labels": classes,
            "matrix": confusion_matrix(y_test, y_pred).tolist(),
        },
    }


def main():
    X_train, X_test, y_train, y_test, classes = load_tfidf_data()
    Y_train_oh = np.eye(len(classes))[y_train]
    results = []

    # 1. Linear Regression (on TruncatedSVD-200 of TF-IDF)
    t0 = time.time()
    svd = TruncatedSVD(n_components=200, random_state=42)
    X_train_svd = svd.fit_transform(X_train)
    X_test_svd = svd.transform(X_test)
    lin = LinearRegression()
    lin.fit(X_train_svd, Y_train_oh)
    y_pred_lin = np.argmax(lin.predict(X_test_svd), axis=1)
    res_lin = build_report(
        "Linear Regression (Multi-Class One-Hot)",
        "TF-IDF (20,000 n-grams 1-2) -> TruncatedSVD (200 components)",
        {"fit_intercept": True, "svd_components": 200, "target_encoding": "one-hot argmax (5 classes)"},
        y_test,
        y_pred_lin,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "linear_regression_results.json").write_text(json.dumps(res_lin, indent=2), encoding="utf-8")
    results.append(res_lin)
    print(f"Linear Regression: {res_lin['accuracy_pct']}%", flush=True)

    # 2. Logistic Regression (directly on 20k TF-IDF)
    t0 = time.time()
    log_reg = LogisticRegression(max_iter=300, C=2.0, random_state=42)
    log_reg.fit(X_train, y_train)
    y_pred_log = log_reg.predict(X_test)
    res_log = build_report(
        "Logistic Regression",
        "TF-IDF (max_features=20000, ngram_range=(1,2), sublinear_tf=True)",
        {"C": 2.0, "max_iter": 300, "solver": "lbfgs"},
        y_test,
        y_pred_log,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "logistic_regression_results.json").write_text(json.dumps(res_log, indent=2), encoding="utf-8")
    results.append(res_log)
    print(f"Logistic Regression: {res_log['accuracy_pct']}%", flush=True)

    # 3. K-Nearest Neighbors (KNN on 20k TF-IDF with cosine metric)
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=15, metric="cosine", n_jobs=-1)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    res_knn = build_report(
        "K-Nearest Neighbors (KNN)",
        "TF-IDF (max_features=20000, ngram_range=(1,2), sublinear_tf=True)",
        {"n_neighbors": 15, "metric": "cosine", "weights": "uniform"},
        y_test,
        y_pred_knn,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "knn_results.json").write_text(json.dumps(res_knn, indent=2), encoding="utf-8")
    results.append(res_knn)
    print(f"KNN: {res_knn['accuracy_pct']}%", flush=True)

    summary = {
        "task": "Task 5 — Linear Regression, Logistic Regression & KNN (TF-IDF)",
        "dataset": "Pre-internshipe-project 100k News Dataset (80,000 train / 10,000 test)",
        "feature_engineering": "TF-IDF (max_features=20000, ngram_range=(1,2), sublinear_tf=True)",
        "models": [
            {
                "model": r["model"],
                "accuracy_pct": r["accuracy_pct"],
                "macro_f1": r["macro_f1"],
                "weighted_f1": r["weighted_f1"],
                "elapsed_seconds": r["elapsed_seconds"],
            }
            for r in results
        ],
        "best_model": max(results, key=lambda x: x["accuracy_pct"])["model"],
    }
    (OUT_DIR / "task5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
