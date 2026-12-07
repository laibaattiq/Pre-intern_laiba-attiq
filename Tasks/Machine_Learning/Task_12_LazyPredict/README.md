# Task 12: LazyPredict Benchmark (TF-IDF SVD-80)

## Objective
Run rapid multi-model benchmarking using **LazyPredict (`LazyClassifier`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Setup (`task12_lazypredict.py`)
- **Train Split:** `15,000` stratified samples | **Test Split:** `10,000` unseen test articles
- **Algorithms Benchmarked:** `LinearSVC`, `LogisticRegression`, `ExtraTreesClassifier`, `RidgeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `DecisionTreeClassifier`

## Leaderboard (`lazypredict_results.json`)
| Model | Test Accuracy | Balanced Accuracy | F1 Score | Time Taken (s) |
| :--- | :---: | :---: | :---: | :---: |
| 🏆 **LinearSVC** | **95.68%** | **95.64%** | **0.9569** | 6.73s |
| **LogisticRegression** | 95.61% | 95.58% | 0.9562 | 0.62s |
| **ExtraTreesClassifier** | 95.20% | 95.14% | 0.9521 | 2.97s |
| **RidgeClassifier** | 95.17% | 95.12% | 0.9518 | 0.14s |
| **RandomForestClassifier** | 95.09% | 95.03% | 0.9510 | 23.81s |
| **KNeighborsClassifier** | 93.34% | 93.32% | 0.9338 | 3.90s |
| **DecisionTreeClassifier** | 91.48% | 91.38% | 0.9148 | 5.06s |

## Files
- `task12_lazypredict.py` — LazyPredict benchmark script
- `lazypredict_leaderboard.csv` — Full LazyPredict leaderboard CSV
- `lazypredict_results.json` — Full metrics JSON
- `README.md` — Task 12 documentation
