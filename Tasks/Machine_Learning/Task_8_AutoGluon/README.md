# Task 8: AutoGluon AutoML Benchmark (TF-IDF SVD-80)

## Objective
Run automated tabular model training and ensembling using **AutoGluon (`autogluon.tabular.TabularPredictor`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Setup (`task8_autogluon.py`)
- **Train Split:** `20,000` stratified samples | **Test Split:** `10,000` unseen test articles
- **Preset & Time Limit:** `medium_quality`, `time_limit=120s`, `eval_metric="accuracy"`

## Leaderboard (`autogluon_results.json`)
| Model | Test Accuracy | Validation Accuracy | Fit Time (s) |
| :--- | :---: | :---: | :---: |
| 🏆 **RandomForestEntr** | **95.31%** | 95.15% | 25.60s |
| **RandomForestGini** | 95.27% | 95.15% | 17.57s |
| **ExtraTreesGini** | 95.15% | 95.60% | 3.51s |
| **WeightedEnsemble_L2** | 95.15% | **95.60%** | 3.61s |
| **ExtraTreesEntr** | 95.12% | 95.05% | 3.18s |

- **Best Predictor Macro F1:** `0.9509` (`57.19s` total runtime)

## Files
- `task8_autogluon.py` — AutoGluon `TabularPredictor` script
- `autogluon_leaderboard.csv` — AutoGluon model leaderboard
- `autogluon_results.json` — Full metrics & leaderboard JSON
- `README.md` — Task 8 documentation
