"""Task 11: H2O AutoML Benchmark on TF-IDF (TruncatedSVD-80) News Features."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import h2o
from h2o.automl import H2OAutoML
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

CACHE_PATH = Path(r"C:\Users\User\.gemini\antigravity\brain\552afd27-944a-43e3-9bcb-4e7daba6365e\scratch\tfidf_svd80_cache.npz")
OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    # Ensure conda OpenJDK is visible on PATH
    java_bin = r"C:\Users\User\anaconda3\envs\automl\Library\bin"
    if Path(java_bin).exists() and java_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")

    h2o.init(max_mem_size="4G", nthreads=-1)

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

    hf_train = h2o.H2OFrame(df_train)
    hf_test = h2o.H2OFrame(df_test)
    hf_train["category"] = hf_train["category"].asfactor()
    hf_test["category"] = hf_test["category"].asfactor()

    aml = H2OAutoML(
        max_runtime_secs=90,
        include_algos=["GLM", "DRF", "GBM", "StackedEnsemble"],
        seed=42,
        nfolds=3,
    )
    aml.train(x=cols, y="category", training_frame=hf_train)

    lb_df = aml.leaderboard.as_data_frame()
    lb_df.to_csv(OUT_DIR / "h2o_leaderboard.csv", index=False)

    preds_df = aml.leader.predict(hf_test).as_data_frame()
    acc = float(accuracy_score(df_test["category"], preds_df["predict"]))
    f1 = float(f1_score(df_test["category"], preds_df["predict"], average="macro"))

    summary = {
        "task": "Task 11 — H2O AutoML (TF-IDF SVD-80)",
        "library": "h2o",
        "train_samples_used": 20000,
        "test_samples": int(len(df_test)),
        "leader_model_id": str(aml.leader.model_id),
        "test_accuracy": round(acc, 4),
        "test_accuracy_pct": round(acc * 100, 2),
        "test_macro_f1": round(f1, 4),
        "leaderboard": lb_df.head(15).to_dict(orient="records"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "h2o_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("H2O Done:", summary["leader_model_id"], summary["test_accuracy_pct"], "%", flush=True)
    h2o.cluster().shutdown(prompt=False)


if __name__ == "__main__":
    main()
