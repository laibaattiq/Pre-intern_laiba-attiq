# Task 7: PyCaret AutoML Benchmark (TF-IDF SVD-80)

## Objective
Run automated model comparison using **PyCaret (`pycaret.classification`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Setup & Models Compared (`task7_pycaret.py`)
- **Train Split:** `20,000` stratified samples (4,000 per class) | **Test Split:** `10,000` unseen test articles
- **Algorithms Benchmarked:** Logistic Regression (`lr`), Ridge Classifier (`ridge`), Linear SVM (`svm` / `SGDClassifier`), Random Forest (`rf`), K-Nearest Neighbors (`knn`), Decision Tree (`dt`)

## Test Set Evaluation (`pycaret_results.json`)
| Model | Test Accuracy | Macro F1 |
| :--- | :---: | :---: |
| 🏆 **Linear SVM (`SGDClassifier`)** | **95.42%** | **0.9535** |
| **Logistic Regression** | 95.34% | 0.9528 |
| **Ridge Classifier** | 95.17% | 0.9510 |
| **Random Forest Classifier** | 95.10% | 0.9503 |
| **K-Nearest Neighbors (`KNN`)** | 94.37% | 0.9432 |
| **Decision Tree Classifier** | 91.35% | 0.9126 |

## Files
- `task7_pycaret.py` — PyCaret AutoML script
- `pycaret_leaderboard.csv` — 3-fold CV leaderboard
- `pycaret_results.json` — CV leaderboard + full 10k test evaluation
- `README.md` — Task 7 documentation
