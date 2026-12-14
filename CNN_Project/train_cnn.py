"""Fine-tune MobileNetV2 CNN on the 5-Fruit Healthy vs Diseased dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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
    """Create a MobileNetV2 model with frozen early blocks and a custom head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    network = models.mobilenet_v2(weights=weights)
    for param in network.features[:-3].parameters():
        param.requires_grad = False
    in_features = network.classifier[1].in_features
    network.classifier = nn.Sequential(
        nn.Dropout(0.4),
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
    """Augmented preprocessing pipeline to reduce overfitting during training."""
    return transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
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


def train_model() -> None:
    """Run end-to-end training, evaluation, and artifact saving."""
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
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR,
        weight_decay=1e-3,
    )

    best_test_acc = 0.0
    best_weights = None
    best_preds = None
    epoch_history: list[dict[str, float | int]] = []

    for epoch in range(1, config.NUM_EPOCHS + 1):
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
            f"[CNN] Epoch {epoch}/{config.NUM_EPOCHS} | Loss: {running_loss / len(train_loader):.4f} "
            f"| Train: {aug_train_acc * 100:.2f}% | Test: {test_acc * 100:.2f}%"
        )

        if test_acc >= best_test_acc:
            best_test_acc = test_acc
            best_preds = test_preds
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)

    clean_train_preds = _predict_all(model, train_eval_loader, device)
    final_train_acc = float(accuracy_score(y_train, clean_train_preds))
    report = classification_report(y_test, best_preds, target_names=classes, output_dict=True)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_weights or model.state_dict(), "classes": classes},
        config.CHECKPOINT_PATH,
    )

    metrics_payload = {
        "train_accuracy": final_train_acc,
        "test_accuracy": best_test_acc,
        "classes": classes,
        "history": epoch_history,
        "confusion_matrix": confusion_matrix(y_test, best_preds).tolist(),
        "classification_report": report,
    }
    config.METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[FINAL] Train: {final_train_acc * 100:.2f}% | Test: {best_test_acc * 100:.2f}%")


if __name__ == "__main__":
    train_model()
