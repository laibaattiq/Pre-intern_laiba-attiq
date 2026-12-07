# Task 9: FLAML AutoML Benchmark (TF-IDF SVD-80)

## Objective
Run fast, lightweight AutoML hyperparameter tuning and model selection using **Microsoft FLAML (`flaml.AutoML`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Setup (`task9_flaml.py`)
- **Train Split:** `80,000` articles | **Test Split:** `10,000` unseen test articles
- **Budget:** `25s` per estimator (`metric="accuracy"`, holdout validation)
- **Estimators Benchmarked:** `lrl2` (L2 Logistic Regression), `lrl1` (L1 Logistic Regression), `xgboost`, `extra_tree`, `kneighbor`, `rf` (Random Forest)

## Results (`flaml_results.json`)
| Estimator | Test Accuracy | Macro F1 | Time (s) |
| :--- | :---: | :---: | :---: |
| 🏆 **`lrl2` (L2 Logistic Regression)** | **95.87%** | **0.9582** | 29.40s |
| **`lrl1` (L1 Logistic Regression)** | 95.84% | 0.9579 | 66.39s |
| **`xgboost`** | 95.59% | 0.9553 | 40.18s |
| **`extra_tree`** | 95.47% | 0.9540 | 35.29s |
| **`kneighbor`** | 94.71% | 0.9466 | 27.70s |
| **`rf` (Random Forest)** | 94.45% | 0.9437 | 26.38s |

## Files
- `task9_flaml.py` — FLAML AutoML benchmark script
- `flaml_results.json` — Per-estimator tuned configs, accuracies, and Macro-F1 scores
- `README.md` — Task 9 documentation
