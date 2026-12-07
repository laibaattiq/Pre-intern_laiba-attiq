# Task 11: H2O AutoML Benchmark (TF-IDF SVD-80)

## Objective
Run distributed in-memory AutoML training and stacked ensembling using **H2O AutoML (`h2o.automl.H2OAutoML`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Setup (`task11_h2o.py`)
- **Train Split:** `20,000` stratified samples | **Test Split:** `10,000` unseen test articles
- **Algorithms Included:** `GLM`, `DRF`, `GBM`, `StackedEnsemble` (`nfolds=3`, `max_runtime_secs=90`)

## Results (`h2o_results.json`)
- **Leader Model:** `StackedEnsemble_BestOfFamily_1_AutoML_1_20261208_15143`
- **Test Accuracy:** **95.38%** (`Macro F1 = 0.9531`, `133.07s` runtime)
- **Top Leaderboard Families:** `StackedEnsemble_BestOfFamily_1` (logloss `0.1399`), `GLM_1` (mean per-class error `0.0466`), `StackedEnsemble_AllModels_1` (logloss `0.1490`), `GBM_1` (logloss `0.1537`)

## Files
- `task11_h2o.py` — H2O AutoML script
- `h2o_leaderboard.csv` — H2O AutoML leaderboard CSV
- `h2o_results.json` — Full metrics & leaderboard JSON
- `README.md` — Task 11 documentation
