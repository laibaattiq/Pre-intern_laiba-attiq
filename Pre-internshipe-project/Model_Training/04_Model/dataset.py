"""PyTorch Dataset for News Article Title + Summary classification."""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset


class NewsClassificationDataset(Dataset):
    """Tokenizes (title, summary) pairs for transformer sequence classification."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        label2id: dict[str, int],
        max_length: int = 96,
    ) -> None:
        sources = df["source"].fillna("").astype(str).tolist() if "source" in df.columns else [""] * len(df)
        orgs = df["entities_org"].fillna("").astype(str).tolist() if "entities_org" in df.columns else [""] * len(df)
        titles = df["title"].fillna("").astype(str).tolist()
        first_part = [f"Source: {s} | Orgs: {o} | {t}" for s, o, t in zip(sources, orgs, titles)]
        summaries = df["summary"].fillna("").astype(str).tolist()
        self.encodings = tokenizer(
            first_part,
            summaries,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(
            [label2id[str(c)] for c in df["category"]],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }
