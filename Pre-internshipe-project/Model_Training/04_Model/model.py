"""Transformer sequence classification model builder and inference helper."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def build_model_and_tokenizer(
    model_name: str,
    label_names: list[str],
    freeze_bottom_layers: int = 4,
):
    """Load pre-trained transformer with classification head and optionally freeze bottom encoder layers."""
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    id2label = {i: lbl for i, lbl in enumerate(label_names)}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_names),
        label2id=label2id,
        id2label=id2label,
    )

    backbone = getattr(model, "roberta", None) or getattr(model, "bert", None)
    if freeze_bottom_layers > 0 and backbone is not None:
        for param in backbone.embeddings.parameters():
            param.requires_grad = False
        for layer in backbone.encoder.layer[:freeze_bottom_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    return model, tokenizer, label2id, id2label


@torch.no_grad()
def predict_article(
    title: str,
    summary: str,
    model,
    tokenizer,
    id2label: dict[int, str],
    device: torch.device,
    max_length: int = 96,
) -> dict:
    """Predict category, category_id, and confidence score for a single article."""
    model.eval()
    text = f"{title} [SEP] {summary}".strip()
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits
    probs = F.softmax(logits, dim=-1).squeeze(0)
    pred_id = int(probs.argmax().item())
    return {
        "predicted_category": id2label[pred_id],
        "predicted_category_id": pred_id,
        "confidence": round(float(probs[pred_id].item()), 4),
    }
