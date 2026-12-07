# Machine Learning & AutoML Tasks (TF-IDF Classification Benchmark)

This directory contains supervised Machine Learning and AutoML tasks trained on **TF-IDF (`20,000` n-grams 1–2)** features (and `TruncatedSVD-80` TF-IDF projections for dense tabular AutoML frameworks) from the **100,000-article news dataset** (`Energy`, `Health`, `Politics`, `Sports`, `Technology`), evaluated on the full **10,000-article unseen test set**.

## Classical ML Tasks (TF-IDF)
- **[Task 5](Task_5/README.md):** Linear Regression (`95.31%`), Logistic Regression (`96.28%`), K-Nearest Neighbors (`94.67%`)
- **[Task 6](Task_6/README.md):** Decision Tree (`93.72%`), Random Forest (`95.65%`), Linear SVM (`96.31%`)

## AutoML Library Tasks (TF-IDF SVD-80 — 1 Library per Task)
- **[Task 7 — PyCaret](Task_7_PyCaret/README.md):** Best: `SGDClassifier` (**95.42%**, `Macro F1 = 0.9535`)
- **[Task 8 — AutoGluon](Task_8_AutoGluon/README.md):** Best: `RandomForestEntr` (**95.31%**) / `WeightedEnsemble_L2` (**95.15%**, `Macro F1 = 0.9509`)
- **[Task 9 — FLAML](Task_9_FLAML/README.md):** Best: `lrl2` (**95.87%**, `Macro F1 = 0.9582`)
- **[Task 10 — TPOT](Task_10_TPOT/README.md):** Best: `LogisticRegression` pipeline (**95.62%**, `Macro F1 = 0.9557`)
- **[Task 11 — H2O AutoML](Task_11_H2O_AutoML/README.md):** Best: `StackedEnsemble_BestOfFamily_1` (**95.38%**, `Macro F1 = 0.9531`)
- **[Task 12 — LazyPredict](Task_12_LazyPredict/README.md):** Best: `LinearSVC` (**95.68%**, `F1 = 0.9569`)

## Overall Benchmark Summary (10,000 Unseen Test Articles)
| Task | Framework / Approach | Best Model | Test Accuracy | Macro / Weighted F1 |
| :--- | :--- | :--- | :---: | :---: |
| Task 5 | Scikit-Learn (TF-IDF) | Logistic Regression | 96.28% | 0.9623 |
| Task 6 | Scikit-Learn (TF-IDF) | 🏆 **Linear SVM (`LinearSVC`)** | **96.31%** | **0.9626** |
| Task 7 | PyCaret (`pycaret`) | `SGDClassifier` | 95.42% | 0.9535 |
| Task 8 | AutoGluon (`autogluon.tabular`) | `RandomForestEntr` / `WeightedEnsemble_L2` | 95.31% / 95.15% | 0.9509 |
| Task 9 | FLAML (`flaml`) | `lrl2` (L2 Logistic Regression) | 95.87% | 0.9582 |
| Task 10 | TPOT (`tpot`) | `LogisticRegression` Pipeline | 95.62% | 0.9557 |
| Task 11 | H2O AutoML (`h2o`) | `StackedEnsemble_BestOfFamily_1` | 95.38% | 0.9531 |
| Task 12 | LazyPredict (`lazypredict`) | `LinearSVC` | 95.68% | 0.9569 |
