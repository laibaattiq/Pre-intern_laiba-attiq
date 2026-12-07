"""Fine-tune pre-trained Transformer on News Article Title + Summary."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from dataset import NewsClassificationDataset
from eval import evaluate_loader
from model import build_model_and_tokenizer


def run_training(config_path: Path | None = None) -> Path:
    base_dir = Path(__file__).resolve().parent
    cfg_path = config_path or (base_dir / "config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    out_dir = (base_dir / cfg["output_dir"]).resolve()
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("train")

    seed = int(cfg["random_seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} | Model: {cfg['model_name']}")

    train_df = pd.read_csv((base_dir / cfg["train_csv"]).resolve())
    val_df = pd.read_csv((base_dir / cfg["val_csv"]).resolve())

    max_train = cfg.get("max_train_samples")
    if max_train and len(train_df) > int(max_train):
        train_df, _ = train_test_split(
            train_df,
            train_size=int(max_train),
            random_state=seed,
            stratify=train_df["category"],
        )
        train_df = train_df.reset_index(drop=True)
        logger.info(f"Using stratified train subset: {len(train_df)} rows (for CPU speed; set max_train_samples=null for full 112k)")
    else:
        logger.info(f"Using full train set: {len(train_df)} rows")
    logger.info(f"Validation set: {len(val_df)} rows")

    model, tokenizer, label2id, id2label = build_model_and_tokenizer(
        cfg["model_name"],
        cfg["label_names"],
        freeze_bottom_layers=int(cfg.get("freeze_bottom_layers", 4)),
    )
    model.to(device)

    train_ds = NewsClassificationDataset(train_df, tokenizer, label2id, max_length=int(cfg["max_length"]))
    val_ds = NewsClassificationDataset(val_df, tokenizer, label2id, max_length=int(cfg["max_length"]))

    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    total_steps = len(train_loader) * int(cfg["epochs"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(cfg.get("warmup_ratio", 0.1))),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_model_path = out_dir / "best_model.pt"

    for epoch in range(1, int(cfg["epochs"]) + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            if step % 20 == 0 or step == len(train_loader):
                logger.info(f"Epoch {epoch}/{cfg['epochs']} | Step {step}/{len(train_loader)} | Train Loss: {running_loss / step:.4f}")

        val_loss, val_acc, val_f1, _, _ = evaluate_loader(model, val_loader, device)
        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch} Summary ({elapsed:.1f}s) | Train Loss: {running_loss / len(train_loader):.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}"
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "label_names": cfg["label_names"],
            "model_name": cfg["model_name"],
            "max_length": int(cfg["max_length"]),
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
        }
        ckpt_file = ckpt_dir / f"ckpkt_{epoch:03d}.pt"
        torch.save(ckpt_payload, ckpt_file)
        logger.info(f"Saved checkpoint: {ckpt_file.name}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(ckpt_payload, best_model_path)
            logger.info(f"Updated best_model.pt (Val Macro-F1 = {best_f1:.4f})")

    logger.info(f"Training complete! Best Val Macro-F1: {best_f1:.4f}")
    return best_model_path


if __name__ == "__main__":
    run_training()
