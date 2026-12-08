"""Streamlit Web App for 5-Category News Classification (96.01% RoBERTa-base) with Theme Switcher & Animations."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import torch
import torch.nn.functional as F

APP_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = APP_DIR / "Model_Training" / "05_Model_Result" / "best_model.pt"

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def build_model_and_tokenizer(model_name: str, label_names: list[str], freeze_bottom_layers: int = 4):
    """Load pre-trained transformer with classification head."""
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label_names), label2id=label2id, id2label=id2label
    )
    return model, tokenizer, label2id, id2label

THEMES = {
    "Midnight Dark": {
        "bg": "linear-gradient(135deg, #090d16 0%, #111827 55%, #0f172a 100%)",
        "sidebar_bg": "#0b1120",
        "card_bg": "rgba(30, 41, 59, 0.72)",
        "text": "#f8fafc",
        "muted": "#cbd5e1",
        "accent": "#38bdf8",
        "hero_bg": "linear-gradient(120deg, #0f172a, #1e293b, #0ea5e9, #1e293b)",
        "border": "rgba(56, 189, 248, 0.30)",
        "input_bg": "#1e293b",
    },
    "Cyber Purple": {
        "bg": "linear-gradient(135deg, #0f0720 0%, #1e1038 55%, #120826 100%)",
        "sidebar_bg": "#140a28",
        "card_bg": "rgba(46, 16, 101, 0.60)",
        "text": "#faf5ff",
        "muted": "#ddd6fe",
        "accent": "#a855f7",
        "hero_bg": "linear-gradient(120deg, #1e1b4b, #581c87, #9333ea, #312e81)",
        "border": "rgba(168, 85, 247, 0.35)",
        "input_bg": "#241242",
    },
    "Emerald Dark": {
        "bg": "linear-gradient(135deg, #041511 0%, #062820 55%, #031914 100%)",
        "sidebar_bg": "#041e18",
        "card_bg": "rgba(6, 78, 59, 0.55)",
        "text": "#ecfdf5",
        "muted": "#a7f3d0",
        "accent": "#10b981",
        "hero_bg": "linear-gradient(120deg, #064e3b, #047857, #10b981, #065f46)",
        "border": "rgba(16, 185, 129, 0.35)",
        "input_bg": "#08352b",
    },
    "Crimson Night": {
        "bg": "linear-gradient(135deg, #16070c 0%, #2a0d16 55%, #14060a 100%)",
        "sidebar_bg": "#1c0910",
        "card_bg": "rgba(76, 15, 34, 0.58)",
        "text": "#fff1f2",
        "muted": "#fecdd3",
        "accent": "#f43f5e",
        "hero_bg": "linear-gradient(120deg, #4c0519, #9f1239, #e11d48, #881337)",
        "border": "rgba(244, 63, 94, 0.35)",
        "input_bg": "#33101b",
    },
    "Clean Light": {
        "bg": "linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%)",
        "sidebar_bg": "#ffffff",
        "card_bg": "rgba(255, 255, 255, 0.90)",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#2563eb",
        "hero_bg": "linear-gradient(120deg, #1e293b, #1d4ed8, #0284c7, #1e293b)",
        "border": "rgba(37, 99, 235, 0.25)",
        "input_bg": "#ffffff",
    },
}

CATEGORY_META = {
    "Energy": {"icon": "⚡", "color": "#22c55e"},
    "Health": {"icon": "🏥", "color": "#14b8a6"},
    "Politics": {"icon": "🏛️", "color": "#3b82f6"},
    "Sports": {"icon": "⚽", "color": "#f97316"},
    "Technology": {"icon": "💻", "color": "#a855f7"},
}

SAMPLES = {
    "⚡ Energy": (
        "Solar Grid Capacity Reaches Record High",
        "Utility-scale solar installations and battery storage surged this quarter, lowering wholesale electricity prices and accelerating the transition away from coal-fired power plants.",
    ),
    "🏥 Health": (
        "New Clinical Trial Shows Promise for Early Alzheimer's Detection",
        "Researchers reported that a simple blood biomarker test accurately detected early-stage cognitive decline in patients years before severe symptoms appeared.",
    ),
    "🏛️ Politics": (
        "Senate Passes Bipartisan Infrastructure and Budget Bill",
        "Lawmakers voted late Thursday to approve the federal spending package following weeks of committee negotiations over tax policy and state allocations.",
    ),
    "⚽ Sports": (
        "Champions League Final Ends in Dramatic Penalty Shootout",
        "After a thrilling 2-2 draw in extra time, the goalkeeper made two decisive saves in the shootout to secure the club's first European trophy in a decade.",
    ),
    "💻 Technology": (
        "Next-Generation AI Chips Boost Data Center Efficiency",
        "The semiconductor maker unveiled a new neural processor architecture designed to cut inference latency and power consumption for large language models.",
    ),
}

st.set_page_config(
    page_title="News AI Classifier | RoBERTa-base",
    page_icon="📰",
    layout="wide",
)

with st.sidebar:
    st.header("🎨 Theme & Colors")
    theme_name = st.selectbox("Choose Background Theme", list(THEMES.keys()), index=0)
    custom_accent = st.color_picker("Custom Accent Color", THEMES[theme_name]["accent"])

t = THEMES[theme_name]
accent = custom_accent

st.markdown(
    f"""
    <style>
    @keyframes gradientShift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    @keyframes fadeInUp {{
        from {{ opacity: 0; transform: translateY(16px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes pulseGlow {{
        0%, 100% {{ box-shadow: 0 0 18px {accent}33; }}
        50% {{ box-shadow: 0 0 30px {accent}66; }}
    }}

    .stApp {{
        background: {t['bg']} !important;
        color: {t['text']} !important;
    }}
    [data-testid="stSidebar"] {{
        background-color: {t['sidebar_bg']} !important;
        border-right: 1px solid {t['border']};
    }}
    [data-testid="stSidebar"] * , .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp span {{
        color: {t['text']} !important;
    }}
    .stTextInput input, .stTextArea textarea {{
        background-color: {t['input_bg']} !important;
        color: {t['text']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }}
    .stTextInput input:focus, .stTextArea textarea:focus {{
        border-color: {accent} !important;
        box-shadow: 0 0 0 2px {accent}44 !important;
    }}
    .stButton > button {{
        border-radius: 12px !important;
        border: 1px solid {t['border']} !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 18px {accent}44 !important;
    }}
    .stButton > button[kind="primary"] {{
        background: {accent} !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: 700 !important;
    }}
    .hero-box {{
        background: {t['hero_bg']};
        background-size: 250% 250%;
        animation: gradientShift 8s ease infinite, fadeInUp 0.6s ease-out;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: #ffffff !important;
        margin-bottom: 1.5rem;
        border: 1px solid {t['border']};
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
    }}
    .hero-title {{
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        color: #ffffff !important;
    }}
    .hero-sub {{
        font-size: 1rem;
        color: #e2e8f0 !important;
        margin: 0;
    }}
    .pred-card {{
        background: {t['card_bg']};
        backdrop-filter: blur(12px);
        padding: 1.6rem;
        border-radius: 16px;
        border: 1px solid {t['border']};
        border-left: 6px solid;
        margin-bottom: 1rem;
        animation: fadeInUp 0.45s ease-out, pulseGlow 3s ease-in-out infinite;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading RoBERTa-base model...")
def load_classifier():
    ckpt_path = CHECKPOINT_PATH
    if not ckpt_path.exists():
        model_url = os.getenv("MODEL_URL", "")
        hf_token = os.getenv("HF_TOKEN", "")
        try:
            if not model_url and "MODEL_URL" in st.secrets:
                model_url = str(st.secrets["MODEL_URL"])
            if not hf_token and "HF_TOKEN" in st.secrets:
                hf_token = str(st.secrets["HF_TOKEN"])
        except Exception:
            pass

        if not model_url:
            raise FileNotFoundError(
                f"Model checkpoint not found at {CHECKPOINT_PATH}. "
                "For Streamlit Cloud, set MODEL_URL in App Secrets pointing to your Hugging Face best_model.pt."
            )

        cache_path = Path.home() / ".cache" / "news_ai_classifier" / "best_model.pt"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if not cache_path.exists():
            headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
            with requests.get(model_url, headers=headers, stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with open(cache_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        ckpt_path = cache_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, tokenizer, _, id2label = build_model_and_tokenizer(
        ckpt["model_name"],
        ckpt["label_names"],
        freeze_bottom_layers=0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, id2label, device, int(ckpt.get("max_length", 192)), ckpt


@torch.no_grad()
def classify_news(title: str, summary: str, model, tokenizer, id2label, device, max_length: int):
    enc = tokenizer(
        title or summary,
        summary if title and summary else None,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    sorted_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
    top_label = next(iter(sorted_scores))
    return top_label, sorted_scores[top_label], sorted_scores


st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📰 AI News Category Classifier</div>
        <div class="hero-sub">
            Powered by fine-tuned <b>RoBERTa-base</b> • Classifies headlines &amp; summaries into
            <b>Energy</b>, <b>Health</b>, <b>Politics</b>, <b>Sports</b>, or <b>Technology</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.divider()
    st.header("⚙️ Model Info")
    st.markdown("- **Architecture:** `roberta-base`")
    st.markdown("- **Categories:** `5` balanced classes")
    st.markdown("- **Test Accuracy:** `96.01%`")
    st.markdown("- **Macro F1:** `0.9602`")
    st.divider()
    st.subheader("🧪 Try a Sample Article")
    for btn_label, (s_title, s_summary) in SAMPLES.items():
        if st.button(btn_label, use_container_width=True):
            st.session_state["title_input"] = s_title
            st.session_state["summary_input"] = s_summary

try:
    model, tokenizer, id2label, device, max_length, ckpt = load_classifier()
    st.sidebar.success(f"Model loaded on `{device.type.upper()}` (Epoch {ckpt.get('epoch', '?')})")
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

col_left, col_right = st.columns([1.15, 1], gap="large")

with col_left:
    st.subheader("✍️ Enter News Article")
    title = st.text_input(
        "Headline (Title)",
        key="title_input",
        placeholder="e.g., Solar Grid Capacity Reaches Record High",
    )
    summary = st.text_area(
        "Article Summary",
        key="summary_input",
        height=180,
        placeholder="Paste or type a 2-5 sentence summary of the news article...",
    )
    predict_clicked = st.button("🚀 Predict Category", type="primary", use_container_width=True)

with col_right:
    st.subheader("🎯 Prediction Result")
    if predict_clicked:
        if not title.strip() and not summary.strip():
            st.warning("Please enter at least a Headline or a Summary.")
        else:
            with st.spinner("Analyzing article..."):
                top_label, top_conf, all_scores = classify_news(
                    title.strip(),
                    summary.strip(),
                    model,
                    tokenizer,
                    id2label,
                    device,
                    max_length,
                )

            meta = CATEGORY_META.get(top_label, {"icon": "🏷️", "color": accent})
            st.markdown(
                f"""
                <div class="pred-card" style="border-left-color: {meta['color']};">
                    <div style="font-size: 0.85rem; font-weight: 700; color: {t['muted']}; text-transform: uppercase;">
                        Predicted Category
                    </div>
                    <div style="font-size: 2.1rem; font-weight: 800; color: {meta['color']}; margin: 0.25rem 0;">
                        {meta['icon']} {top_label}
                    </div>
                    <div style="font-size: 1.05rem; color: {t['text']};">
                        Confidence: <b>{top_conf * 100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Confidence Across All 5 Categories**")
            for cat, score in all_scores.items():
                c_icon = CATEGORY_META.get(cat, {}).get("icon", "🏷️")
                st.write(f"{c_icon} **{cat}** — `{score * 100:.2f}%`")
                st.progress(min(max(score, 0.0), 1.0))

            chart_df = pd.DataFrame(
                {"Category": list(all_scores.keys()), "Confidence (%)": [v * 100 for v in all_scores.values()]}
            ).set_index("Category")
            st.bar_chart(chart_df)
    else:
        st.info("Enter a **Headline** and **Summary** on the left (or pick a sample from the sidebar) and click **Predict Category**.")
