"""Shared evaluation loop for validation and testing."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


@torch.no_grad()
def evaluate_loader(model, loader, device: torch.device) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (avg_loss, accuracy, macro_f1, y_true, y_pred)."""
    model.eval()
    total_loss = 0.0
    preds_all = []
    labels_all = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += float(outputs.loss.item()) * len(labels)
        preds_all.append(outputs.logits.argmax(dim=-1).cpu().numpy())
        labels_all.append(labels.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(labels_all)
    avg_loss = total_loss / max(1, len(y_true))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, macro_f1, y_true, y_pred
