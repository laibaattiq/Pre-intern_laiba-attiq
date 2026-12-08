# Model_Training_2 — Results Directory (`05_Model_Result/`)

Run [`../04_Model/Train_DeBERTa_Threshold_AUC_Colab.ipynb`](../04_Model/Train_DeBERTa_Threshold_AUC_Colab.ipynb) on Google Colab (GPU) to generate and save:

- `best_model.pt` — Best `microsoft/deberta-v3-base` checkpoint (Early Stopping on `val_macro_f1`)
- `training_curves.png` — Train/Val Loss and Train/Val Accuracy across epochs
- `confusion_matrix.png` — 5×5 Test Confusion Matrix
- `roc_curve.png` — Multi-Class One-vs-Rest ROC Curves + Per-Class AUC
- `threshold_optimization.png` — Per-class optimal thresholds & Macro-F1 gain
- `roc_auc_report.json` — Macro, Weighted, and Per-Class ROC-AUC + optimal thresholds
- `accuracy_summary_report.txt` & `test_report.txt` — Detailed epoch & test reports
