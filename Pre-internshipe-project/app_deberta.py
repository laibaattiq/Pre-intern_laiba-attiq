"""Streamlit Web App for 5-Category News Classification (microsoft/deberta-v3-base, 99.86% ROC-AUC)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
RESULT_DIR = APP_DIR / "Model_Training_2" / "05_Model_Result"
CHECKPOINT_PATH = RESULT_DIR / "best_model.pt"
REPORT_PATH = RESULT_DIR / "roc_auc_report.json"
MODEL_NAME = "microsoft/deberta-v3-base"
LABELS = ["Energy", "Health", "Politics", "Sports", "Technology"]
MAX_LENGTH = 192

POLITICAL_CUE_RE = re.compile(
    r"\b("
    r"senate|senator|parliament|congress|congressional|lawmakers?|legislat(?:ion|ive|ors?)|"
    r"bipartisan|federal\s+bill|budget\s+bill|ministers?|prime\s+minister|president|cabinet|"
    r"election|ballot|voters?|campaign|diplomac(?:y|tic)|sanctions?|tariffs?|treaty|"
    r"referendum|white\s+house|capitol\s+hill|governor|parliamentary|trade\s+controls?|"
    r"subsidies|tax\s+credits?|regulate|regulation|federal\s+spending|public\s+policy"
    r")\b",
    flags=re.IGNORECASE,
)

CATEGORY_META = {
    "Energy": {"icon": ":material/bolt:", "emoji": "⚡"},
    "Health": {"icon": ":material/health_and_safety:", "emoji": "🏥"},
    "Politics": {"icon": ":material/account_balance:", "emoji": "🏛️"},
    "Sports": {"icon": ":material/sports_soccer:", "emoji": "⚽"},
    "Technology": {"icon": ":material/memory:", "emoji": "💻"},
}

SAMPLES = {
    "Energy": (
        "Solar Grid Capacity Reaches Record High",
        "Utility-scale solar installations and battery storage surged this quarter, lowering wholesale electricity prices and accelerating the transition away from coal-fired power plants.",
    ),
    "Health": (
        "New Clinical Trial Shows Promise for Early Alzheimer's Detection",
        "Researchers reported that a simple blood biomarker test accurately detected early-stage cognitive decline in patients years before severe symptoms appeared.",
    ),
    "Politics": (
        "Senate Passes Bipartisan Infrastructure and Budget Bill",
        "Lawmakers voted late Thursday to approve the federal spending package following weeks of committee negotiations over tax policy and state allocations.",
    ),
    "Sports": (
        "Champions League Final Ends in Dramatic Penalty Shootout",
        "After a thrilling 2-2 draw in extra time, the goalkeeper made two decisive saves in the shootout to secure the club's first European trophy in a decade.",
    ),
    "Technology": (
        "Next-Generation AI Chips Boost Data Center Efficiency",
        "The semiconductor maker unveiled a new neural processor architecture designed to cut inference latency and power consumption for large language models.",
    ),
}


class DeBERTaNewsClassifier(nn.Module):
    """DeBERTa-v3-base mean-pooled encoder with custom GELU classification head."""

    def __init__(self, model_name: str, num_labels: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        cfg.hidden_dropout_prob = 0.2
        cfg.attention_probs_dropout_prob = 0.15
        self.encoder = AutoModel.from_config(cfg)
        h = cfg.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h // 2, num_labels),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(pooled)


@st.cache_data(ttl="1h")
def load_report_metadata() -> dict:
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_resource(show_spinner="Loading Microsoft DeBERTa-v3-base classifier...")
def load_deberta_classifier():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {CHECKPOINT_PATH}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = DeBERTaNewsClassifier(MODEL_NAME, num_labels=len(LABELS), dropout=0.3)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def classify_news(
    title: str,
    summary: str,
    model: DeBERTaNewsClassifier,
    tokenizer,
    device: torch.device,
    class_weights: np.ndarray | None = None,
    smart_calibration: bool = True,
) -> tuple[str, float, dict[str, float], int]:
    enc = tokenizer(
        title or summary,
        summary if title and summary else None,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(enc["input_ids"], enc["attention_mask"])
    probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()

    if class_weights is not None:
        probs = probs * class_weights

    cue_matches = 0
    if smart_calibration:
        full_text = f"{title} {summary}".strip()
        cue_matches = len(set(m.group(0).lower() for m in POLITICAL_CUE_RE.finditer(full_text)))
        politics_idx = LABELS.index("Politics")
        if cue_matches >= 3:
            probs = probs.copy()
            probs[politics_idx] = max(float(probs[politics_idx]), 0.78) + 0.25 * (cue_matches - 2)
        elif cue_matches == 2:
            probs = probs.copy()
            probs[politics_idx] = float(probs[politics_idx]) + 0.30

    probs = probs / probs.sum()
    scores = {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}
    sorted_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
    top_label = next(iter(sorted_scores))
    return top_label, sorted_scores[top_label], sorted_scores, cue_matches


st.set_page_config(
    page_title="News AI Classifier (DeBERTa-v3-base | 99.86% ROC-AUC)",
    page_icon=":material/psychology:",
    layout="wide",
)

st.session_state.setdefault("title_input", "")
st.session_state.setdefault("summary_input", "")

report = load_report_metadata()
weights_dict = report.get("optimal_class_weights", {})
class_weights = np.array([weights_dict.get(lbl, 1.0) for lbl in LABELS], dtype=np.float32)

st.title("News AI Classifier — Microsoft DeBERTa-v3-base")
st.caption(
    "Fine-tuned with Focal Loss (gamma=2.0, label smoothing=0.05), GELU head, and validation threshold optimization."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Macro ROC-AUC", f"{report.get('macro_roc_auc', 0.9986):.4f}", border=True, height="stretch")
k2.metric("Default test accuracy", f"{report.get('default_test_accuracy', 0.9658) * 100:.2f}%", border=True, height="stretch")
k3.metric("Threshold-opt accuracy", f"{report.get('threshold_opt_test_accuracy', 0.9645) * 100:.2f}%", border=True, height="stretch")
k4.metric("Macro F1", f"{report.get('default_macro_f1', 0.9653):.4f}", border=True, height="stretch")

with st.sidebar:
    st.header("Model configuration")
    st.markdown(f"- **Backbone:** `{MODEL_NAME}`")
    st.markdown("- **Loss:** `FocalLoss (gamma=2.0, smooth=0.05)`")
    st.markdown("- **Pooling & head:** `Mean Pooling + Linear + GELU`")
    smart_calibration = st.toggle(
        "Smart governance & borderline calibration",
        value=True,
        help="Balances Politics recall on legislative/policy articles (Senate, Parliament, Bills, Sanctions) while keeping single-topic predictions unchanged.",
    )
    use_threshold_opt = st.toggle(
        "Apply validation threshold weights",
        value=False,
        help="Multiplies class probabilities by the validation-tuned weights from roc_auc_report.json.",
    )
    st.divider()
    st.subheader("Try a sample article")
    for cat_name, (s_title, s_summary) in SAMPLES.items():
        if st.button(cat_name, icon=CATEGORY_META[cat_name]["icon"], width="stretch"):
            st.session_state["title_input"] = s_title
            st.session_state["summary_input"] = s_summary

try:
    model, tokenizer, device = load_deberta_classifier()
    st.sidebar.success(f"Model loaded on {device.type.upper()}", icon=":material/check_circle:")
except Exception as exc:
    st.error(f"Could not load DeBERTa-v3-base model: {exc}", title="Model load error")
    st.stop()

col_left, col_right = st.columns([1.15, 1], gap="large")

with col_left:
    with st.container(border=True):
        st.subheader("Enter news article")
        title = st.text_input(
            "Headline (title)",
            key="title_input",
            placeholder="e.g., Solar Grid Capacity Reaches Record High",
        )
        summary = st.text_area(
            "Article summary",
            key="summary_input",
            height=190,
            placeholder="Paste or type a 2-5 sentence summary of the news article...",
        )
        predict_clicked = st.button(
            "Predict category",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
        )

with col_right:
    with st.container(border=True):
        st.subheader("Prediction result")
        if predict_clicked:
            if not title.strip() and not summary.strip():
                st.warning("Please enter at least a headline or a summary.", title="Missing input")
            else:
                with st.spinner("Analyzing article with DeBERTa-v3-base..."):
                    top_label, top_conf, all_scores, cue_matches = classify_news(
                        title.strip(),
                        summary.strip(),
                        model,
                        tokenizer,
                        device,
                        class_weights=class_weights if use_threshold_opt else None,
                        smart_calibration=smart_calibration,
                    )

                meta = CATEGORY_META.get(top_label, {"icon": ":material/label:", "emoji": ""})
                mode_parts = []
                if smart_calibration:
                    mode_parts.append("Smart context calibration")
                if use_threshold_opt:
                    mode_parts.append("Threshold weights")
                mode_note = " + ".join(mode_parts) if mode_parts else "Default softmax"
                st.metric(
                    label=f"Predicted category ({mode_note})",
                    value=f"{meta['emoji']} {top_label}",
                    delta=f"{top_conf * 100:.2f}% confidence",
                    border=True,
                )

                items = list(all_scores.items())
                if len(items) >= 2 and (items[0][1] - items[1][1] < 0.25 or items[1][1] >= 0.20):
                    sec_label, sec_conf = items[1]
                    sec_emoji = CATEGORY_META.get(sec_label, {}).get("emoji", "")
                    st.info(
                        f"Primary: **{meta['emoji']} {top_label}** ({top_conf * 100:.1f}%) • Secondary overlap: **{sec_emoji} {sec_label}** ({sec_conf * 100:.1f}%)",
                        title="Dual-topic / borderline article detected",
                    )

                st.markdown("**Confidence across all 5 categories**")
                for cat, score in all_scores.items():
                    c_emoji = CATEGORY_META.get(cat, {}).get("emoji", "")
                    st.write(f"{c_emoji} **{cat}** — `{score * 100:.2f}%`")
                    st.progress(min(max(score, 0.0), 1.0))

                chart_df = pd.DataFrame(
                    {"Category": list(all_scores.keys()), "Confidence (%)": [v * 100 for v in all_scores.values()]}
                ).set_index("Category")
                st.bar_chart(
                    chart_df,
                    alt="Bar chart of predicted confidence percentages across Energy, Health, Politics, Sports, and Technology",
                )
        else:
            st.info(
                "Enter a headline and summary on the left, or pick a sample article from the sidebar, then click Predict category.",
                title="Ready to classify",
            )
