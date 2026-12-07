# Machine Learning Tasks (TF-IDF Classification Benchmark)

This directory contains supervised Machine Learning tasks trained on **TF-IDF (`20,000` n-grams 1–2)** features extracted from the **100,000-article news dataset** (`80,000` train / `10,000` test across `Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Task Breakdown
- **[Task 5](Task_5/README.md):** Linear Regression, Logistic Regression, and K-Nearest Neighbors (KNN)
- **[Task 6](Task_6/README.md):** Decision Tree, Random Forest, and Linear SVM

## Overall Comparison (TF-IDF)
| Task | Model | Test Accuracy | Macro F1 | Weighted F1 | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Task 5 | Linear Regression (One-Hot) | 95.31% | 0.9526 | 0.9533 | 22.89s |
| Task 5 | Logistic Regression | 96.28% | 0.9623 | 0.9629 | 4.18s |
| Task 5 | K-Nearest Neighbors (KNN) | 94.67% | 0.9460 | 0.9466 | 27.59s |
| Task 6 | Decision Tree | 93.72% | 0.9362 | 0.9372 | 16.45s |
| Task 6 | Random Forest | 95.65% | 0.9559 | 0.9566 | 46.94s |
| Task 6 | 🏆 **Linear SVM (`LinearSVC`)** | **96.31%** | **0.9626** | **0.9631** | **5.29s** |
