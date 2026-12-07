"""Task 6: Classical Machine Learning (TF-IDF) — Decision Tree, Random Forest, and Linear SVM."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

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
    results = []

    svd = TruncatedSVD(n_components=80, random_state=42)
    X_train_svd = svd.fit_transform(X_train)
    X_test_svd = svd.transform(X_test)

    # 1. Decision Tree (on TruncatedSVD-80 of TF-IDF)
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=20, min_samples_leaf=10, random_state=42)
    dt.fit(X_train_svd, y_train)
    y_pred_dt = dt.predict(X_test_svd)
    res_dt = build_report(
        "Decision Tree",
        "TF-IDF (20,000 n-grams 1-2) -> TruncatedSVD (80 components)",
        {"max_depth": 20, "min_samples_leaf": 10, "svd_components": 80, "random_state": 42},
        y_test,
        y_pred_dt,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "decision_tree_results.json").write_text(json.dumps(res_dt, indent=2), encoding="utf-8")
    results.append(res_dt)
    print(f"Decision Tree: {res_dt['accuracy_pct']}%", flush=True)

    # 2. Random Forest (on TruncatedSVD-80 of TF-IDF)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=150, max_depth=28, n_jobs=-1, random_state=42)
    rf.fit(X_train_svd, y_train)
    y_pred_rf = rf.predict(X_test_svd)
    res_rf = build_report(
        "Random Forest",
        "TF-IDF (20,000 n-grams 1-2) -> TruncatedSVD (80 components)",
        {"n_estimators": 150, "max_depth": 28, "svd_components": 80, "random_state": 42},
        y_test,
        y_pred_rf,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "random_forest_results.json").write_text(json.dumps(res_rf, indent=2), encoding="utf-8")
    results.append(res_rf)
    print(f"Random Forest: {res_rf['accuracy_pct']}%", flush=True)

    # 3. Linear SVM (directly on 20k TF-IDF)
    t0 = time.time()
    svm = LinearSVC(C=1.0, random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    res_svm = build_report(
        "Linear SVM (LinearSVC)",
        "TF-IDF (max_features=20000, ngram_range=(1,2), sublinear_tf=True)",
        {"C": 1.0, "loss": "squared_hinge", "random_state": 42},
        y_test,
        y_pred_svm,
        classes,
        time.time() - t0,
    )
    (OUT_DIR / "linear_svm_results.json").write_text(json.dumps(res_svm, indent=2), encoding="utf-8")
    results.append(res_svm)
    print(f"Linear SVM: {res_svm['accuracy_pct']}%", flush=True)

    summary = {
        "task": "Task 6 — Decision Tree, Random Forest & Linear SVM (TF-IDF)",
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
    (OUT_DIR / "task6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
