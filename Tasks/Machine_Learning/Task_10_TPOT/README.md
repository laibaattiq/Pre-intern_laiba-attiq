# Task 10: TPOT AutoML Benchmark (TF-IDF SVD-80)

## Objective
Run genetic-programming pipeline optimization using **TPOT (`TPOTClassifier`)** on **TF-IDF (`TruncatedSVD-80`)** features across the 5 news categories (`Energy`, `Health`, `Politics`, `Sports`, `Technology`).

## Search Space & Setup (`task10_tpot.py`)
- **Train Split:** `15,000` stratified samples | **Test Split:** `10,000` unseen test articles
- **Operators Included:** `LogisticRegression`, `LinearSVC`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`
- **Genetic Search:** `cv=3`, `population_size=12`, `max_time_mins=2`

## Results (`tpot_results.json`)
- **Best Pipeline:** `LogisticRegression(CombineDFs(input_matrix, input_matrix), C=5.0, max_iter=300)`
- **Test Accuracy:** **95.62%** (`Macro F1 = 0.9557`)

## Files
- `task10_tpot.py` — TPOT genetic AutoML script
- `tpot_best_pipeline.py` — Auto-exported best Python pipeline from TPOT
- `tpot_results.json` — Best pipeline, evaluated individuals, and test metrics
- `README.md` — Task 10 documentation
