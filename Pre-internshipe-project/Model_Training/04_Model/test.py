"""Evaluate best_model.pt on held-out test.csv and run single-article inference demo."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from dataset import NewsClassificationDataset
from eval import evaluate_loader
from model import build_model_and_tokenizer, predict_article


def run_testing(config_path: Path | None = None) -> Path:
    base_dir = Path(__file__).resolve().parent
    cfg_path = config_path or (base_dir / "config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    out_dir = (base_dir / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "test.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model_path = out_dir / "best_model.pt"
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)

    model, tokenizer, label2id, id2label = build_model_and_tokenizer(
        ckpt["model_name"],
        ckpt["label_names"],
        freeze_bottom_layers=0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    test_df = pd.read_csv((base_dir / cfg["test_csv"]).resolve())
    logger.info(f"Loaded best_model.pt (epoch {ckpt['epoch']}) | Test samples: {len(test_df)}")

    test_ds = NewsClassificationDataset(test_df, tokenizer, label2id, max_length=int(ckpt["max_length"]))
    test_loader = DataLoader(test_ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False)

    test_loss, acc, macro_f1, y_true, y_pred = evaluate_loader(model, test_loader, device)
    prec, rec, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
    cls_rep = classification_report(y_true, y_pred, target_names=ckpt["label_names"], digits=4)
    cm = confusion_matrix(y_true, y_pred)

    # Error analysis: sample up to 5 misclassified articles
    err_idx = np.where(y_true != y_pred)[0][:5]
    err_lines = []
    for i in err_idx:
        err_lines.append(
            f"  - True: {id2label[int(y_true[i])]} | Pred: {id2label[int(y_pred[i])]} | Title: {str(test_df.iloc[i]['title'])[:100]}"
        )

    # Single-article inference demo
    demo_row = test_df.iloc[0]
    demo_pred = predict_article(
        str(demo_row["title"]),
        str(demo_row["summary"]),
        model,
        tokenizer,
        id2label,
        device,
        max_length=int(ckpt["max_length"]),
    )

    report_text = "\n".join([
        "=== TRANSFORMER NEWS CLASSIFICATION TEST REPORT ===",
        f"Model: {ckpt['model_name']} (Best Epoch: {ckpt['epoch']})",
        f"Test Samples: {len(test_df)}",
        f"Test Loss: {test_loss:.4f}",
        f"Accuracy: {acc:.4f} ({acc*100:.2f}%)",
        f"Weighted Precision: {prec:.4f}",
        f"Weighted Recall: {rec:.4f}",
        f"Weighted F1-Score: {f1_w:.4f}",
        f"Macro F1-Score: {macro_f1:.4f}",
        "",
        "--- Classification Report ---",
        cls_rep,
        "--- Confusion Matrix (rows=true, cols=pred) ---",
        f"Labels: {ckpt['label_names']}",
        str(cm),
        "",
        "--- Sample Error Analysis ---",
        *err_lines,
        "",
        "--- Single-Article Inference Demo ---",
        f"Title: {str(demo_row['title'])[:100]}",
        f"True Category: {demo_row['category']}",
        f"Prediction: {demo_pred}",
    ])

    report_path = out_dir / "test_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    logger.info(f"Test Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Saved {report_path}")
    print(report_text)
    return report_path


if __name__ == "__main__":
    run_testing()
