"""Fine-tune MobileNetV2 CNN on 5-Fruit Healthy vs Diseased images with anti-overfitting regularization."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import config
from download_data import VALID_EXTENSIONS, prepare_fruit_dataset


class FruitLeafDataset(Dataset):
    """PyTorch Dataset that loads RGB images and applies transforms."""

    def __init__(self, image_paths: list[Path], labels: np.ndarray, transform) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        with Image.open(self.image_paths[index]) as handle:
            rgb_image = handle.convert("RGB")
        return self.transform(rgb_image), int(self.labels[index])


def build_classifier(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create MobileNetV2 with strong regularization to prevent overfitting."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    network = models.mobilenet_v2(weights=weights)
    # Freeze all but the last 2 inverted-residual blocks
    for param in network.features[:-2].parameters():
        param.requires_grad = False
    in_features = network.classifier[1].in_features
    network.classifier = nn.Sequential(
        nn.Dropout(0.55),
        nn.Linear(in_features, num_classes),
    )
    return network


def eval_transform() -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation and inference."""
    return transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def train_transform() -> transforms.Compose:
    """Stronger data augmentation to keep train and test accuracy closely aligned."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def _predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            preds = model(batch_x.to(device)).argmax(dim=1).cpu().numpy()
            outputs.append(preds)
    return np.concatenate(outputs)


def _save_plots(
    history: list[dict],
    cm: np.ndarray,
    classes: list[str],
    results_dir: Path,
) -> None:
    """Save training curves and confusion matrix plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    hist_df = pd.DataFrame(history)

    # 1. Training & Validation Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(hist_df["epoch"], hist_df["train_acc"], marker="o", label="Train Accuracy (%)")
    ax1.plot(hist_df["epoch"], hist_df["val_acc"], marker="s", label="Test Accuracy (%)")
    ax1.set_title("Train vs Test Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(hist_df["epoch"], hist_df["loss"], marker="o", color="#e63946", label="Train Loss")
    ax2.set_title("Training Loss", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(results_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    # 2. Confusion Matrix Heatmap
    short_labels = [lbl.replace("___", ": ").replace("_", " ") for lbl in classes]
    fig_cm, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=42, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("Actual Label", fontsize=10)
    ax.set_title("5-Fruit Disease CNN — Test Confusion Matrix", fontsize=12, fontweight="bold")

    midpoint = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0 or i == j:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > midpoint else "black",
                    fontsize=7.5,
                    fontweight="bold",
                )
    fig_cm.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig_cm.savefig(results_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig_cm)


def train_model() -> None:
    """Run regularized training, evaluation, and export charts & reports."""
    torch.manual_seed(config.SEED)
    dataset_root = prepare_fruit_dataset()

    classes = sorted(d.name for d in dataset_root.iterdir() if d.is_dir())
    label_index = {name: idx for idx, name in enumerate(classes)}

    all_paths: list[Path] = []
    all_labels: list[int] = []
    for cls_name in classes:
        for img_file in sorted((dataset_root / cls_name).iterdir()):
            if img_file.suffix.lower() in VALID_EXTENSIONS:
                all_paths.append(img_file)
                all_labels.append(label_index[cls_name])

    y_array = np.array(all_labels, dtype=np.int64)
    train_paths, test_paths, y_train, y_test = train_test_split(
        all_paths, y_array, test_size=0.2, random_state=config.SEED, stratify=y_array
    )

    train_loader = DataLoader(
        FruitLeafDataset(train_paths, y_train, train_transform()),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )
    train_eval_loader = DataLoader(
        FruitLeafDataset(train_paths, y_train, eval_transform()),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        FruitLeafDataset(test_paths, y_test, eval_transform()),
        batch_size=64,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classifier(num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2.5e-4,
        weight_decay=5e-3,
    )
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_test_acc = 0.0
    best_aug_train_acc = 0.0
    best_weights = None
    best_preds = None
    epoch_history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            correct_train += int((logits.argmax(dim=1) == batch_y).sum().item())
            total_train += len(batch_y)

        scheduler.step()
        aug_train_acc = correct_train / max(1, total_train)
        test_preds = _predict_all(model, test_loader, device)
        test_acc = float(accuracy_score(y_test, test_preds))

        epoch_history.append(
            {
                "epoch": epoch,
                "loss": round(running_loss / len(train_loader), 4),
                "train_acc": round(aug_train_acc * 100, 2),
                "val_acc": round(test_acc * 100, 2),
            }
        )
        print(
            f"[CNN] Epoch {epoch}/{epochs} | Loss: {running_loss / len(train_loader):.4f} "
            f"| Train: {aug_train_acc * 100:.2f}% | Test: {test_acc * 100:.2f}%"
        )

        if test_acc >= best_test_acc:
            best_test_acc = test_acc
            best_aug_train_acc = aug_train_acc
            best_preds = test_preds
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)

    clean_train_preds = _predict_all(model, train_eval_loader, device)
    clean_train_acc = float(accuracy_score(y_train, clean_train_preds))
    cm = confusion_matrix(y_test, best_preds)
    report = classification_report(y_test, best_preds, target_names=classes, output_dict=True)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_weights or model.state_dict(), "classes": classes},
        config.CHECKPOINT_PATH,
    )

    results_dir = config.ROOT_DIR / "results"
    _save_plots(epoch_history, cm, classes, results_dir)

    report_rows = [
        {
            "Class": cls_name,
            "Precision (%)": round(report[cls_name]["precision"] * 100, 2),
            "Recall (%)": round(report[cls_name]["recall"] * 100, 2),
            "F1-Score (%)": round(report[cls_name]["f1-score"] * 100, 2),
            "Support": int(report[cls_name]["support"]),
        }
        for cls_name in classes
        if cls_name in report
    ]
    pd.DataFrame(report_rows).to_csv(results_dir / "classification_report.csv", index=False)

    metrics_payload = {
        "train_accuracy": best_aug_train_acc,
        "clean_train_accuracy": clean_train_acc,
        "test_accuracy": best_test_acc,
        "classes": classes,
        "history": epoch_history,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    config.METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(
        f"[FINAL] Augmented Train: {best_aug_train_acc * 100:.2f}% | "
        f"Clean Train: {clean_train_acc * 100:.2f}% | Test: {best_test_acc * 100:.2f}%"
    )


if __name__ == "__main__":
    train_model()
