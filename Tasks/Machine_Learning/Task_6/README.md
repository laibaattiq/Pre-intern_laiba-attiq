# Task 6: Classical Machine Learning (TF-IDF) — Decision Tree, Random Forest & Linear SVM

## Objective
Train and evaluate three more supervised Machine Learning classifiers on the **100,000-article balanced & verified news dataset** (`80,000` train / `10,000` test) using **TF-IDF** text features across 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Feature Engineering (TF-IDF)
- **Input Text:** `source + title + summary`
- **Vectorizer:** `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")`
- **Dimensionality Reduction (for Tree / Forest):** `TruncatedSVD(n_components=80, random_state=42)`

## Models Implemented (`task6_models.py`)
1. **Decision Tree:**
   - `DecisionTreeClassifier(max_depth=20, min_samples_leaf=10, random_state=42)` on `TruncatedSVD-80` TF-IDF features.
   - **Test Accuracy:** **93.72%** (`Macro F1 = 0.9362`)
2. **Random Forest:**
   - Ensemble of `150` decision trees (`max_depth=28`) on `TruncatedSVD-80` TF-IDF features.
   - **Test Accuracy:** **95.65%** (`Macro F1 = 0.9559`)
3. **Linear SVM (`LinearSVC`):**
   - Maximum-margin linear support vector classifier (`C = 1.0`, `loss = "squared_hinge"`) directly on `20,000` TF-IDF features.
   - **Test Accuracy:** **96.31%** (`Macro F1 = 0.9626`) — *Best in Task 6 & Overall Classical ML*

## Results Summary (`task6_summary.json`)
| Model | Test Accuracy | Macro F1 | Weighted F1 | Training + Eval Time |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | **93.72%** | 0.9362 | 0.9372 | 16.45s |
| **Random Forest** | **95.65%** | 0.9559 | 0.9566 | 46.94s |
| 🏆 **Linear SVM (`LinearSVC`)** | **96.31%** | **0.9626** | **0.9631** | **5.29s** |

## Files in `Task_6/`
- `task6_models.py` — End-to-end TF-IDF training & evaluation script
- `decision_tree_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `random_forest_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `linear_svm_results.json` — Full metrics, per-class precision/recall/F1, and confusion matrix
- `task6_summary.json` — Combined Task 6 comparison summary
- `README.md` — Task 6 documentation
