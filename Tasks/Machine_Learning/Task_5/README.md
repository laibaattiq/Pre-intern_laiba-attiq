# Task 5: Classical Machine Learning (TF-IDF) — Linear Regression, Logistic Regression & KNN

## Objective
Train and evaluate three classical supervised Machine Learning models on the **100,000-article balanced & verified news dataset** (`80,000` train / `10,000` test) using **TF-IDF** text features across 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Feature Engineering (TF-IDF)
- **Input Text:** `source + title + summary`
- **Vectorizer:** `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")`
- **Dimensionality Reduction (for Linear Regression):** `TruncatedSVD(n_components=200, random_state=42)`

## Models Implemented (`task5_models.py`)
1. **Linear Regression (Multi-Class One-Hot Argmax):**
   - Fit ordinary least squares on 5-class one-hot targets using `TruncatedSVD-200` TF-IDF features and predicted class via `argmax`.
   - **Test Accuracy:** **95.31%** (`Macro F1 = 0.9526`)
2. **Logistic Regression:**
   - Multinomial logistic regression (`C = 2.0`, `max_iter = 300`, `solver = "lbfgs"`) directly on `20,000` TF-IDF features.
   - **Test Accuracy:** **96.28%** (`Macro F1 = 0.9623`) — *Best in Task 5*
3. **K-Nearest Neighbors (KNN):**
   - Distance-based classifier (`n_neighbors = 15`, `metric = "cosine"`) on `20,000` TF-IDF features.
   - **Test Accuracy:** **94.67%** (`Macro F1 = 0.9460`)

## Results Summary (`task5_summary.json`)
| Model | Test Accuracy | Macro F1 | Weighted F1 | Training + Eval Time |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression (One-Hot)** | **95.31%** | 0.9526 | 0.9533 | 22.89s |
| 🏆 **Logistic Regression** | **96.28%** | **0.9623** | **0.9629** | **4.18s** |
| **K-Nearest Neighbors (KNN)** | **94.67%** | 0.9460 | 0.9466 | 27.59s |

## Files in `Task_5/`
- `task5_models.py` — End-to-end TF-IDF training & evaluation script
- `linear_regression_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `logistic_regression_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `knn_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `task5_summary.json` — Combined Task 5 comparison summary
- `README.md` — Task 5 documentation
