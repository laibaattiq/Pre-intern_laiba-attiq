"""Streamlit Web Application for 5-Fruit Health & Disease Detection."""

from __future__ import annotations

import json
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

import config
from train_cnn import build_classifier, eval_transform

st.set_page_config(page_title="5-Fruit Disease CNN Detector", page_icon="🍎", layout="wide")


@st.cache_resource
def load_trained_model():
    """Load the fine-tuned MobileNetV2 checkpoint once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=True)
    classes = list(checkpoint["classes"])
    model = build_classifier(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes, device


def render_confusion_matrix(matrix: np.ndarray, labels: list[str]):
    """Render a clean confusion matrix heatmap figure."""
    display_labels = [lbl.replace("___", ": ").replace("_", " ") for lbl in labels]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    heatmap = ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(display_labels)))
    ax.set_yticks(range(len(display_labels)))
    ax.set_xticklabels(display_labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticklabels(display_labels, fontsize=7.5)
    ax.set_xlabel("Predicted Label", fontsize=9)
    ax.set_ylabel("Actual Label", fontsize=9)
    ax.set_title("Test Confusion Matrix (5-Fruit Disease CNN)", fontsize=11, fontweight="bold")

    midpoint = matrix.max() / 2.0 if matrix.size else 0
    for row_i in range(matrix.shape[0]):
        for col_j in range(matrix.shape[1]):
            if matrix[row_i, col_j] > 0 or row_i == col_j:
                ax.text(
                    col_j,
                    row_i,
                    str(matrix[row_i, col_j]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row_i, col_j] > midpoint else "black",
                    fontsize=7.5,
                    fontweight="bold",
                )
    fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def _pick_sample_image() -> str | None:
    """Find a sample image in `data/` if available."""
    if not config.DATA_DIR.exists():
        return None
    candidates = list(config.DATA_DIR.rglob("*.jpg")) + list(config.DATA_DIR.rglob("*.png"))
    if not candidates:
        return None
    return str(random.Random(config.SEED).choice(candidates))


def main() -> None:
    st.title("🍎 5-Fruit Health & Disease Detector (MobileNetV2 CNN)")
    st.caption("Supported Fruits: Apple, Banana, Mango, Orange, Cherry — Healthy vs Diseased")

    if not config.CHECKPOINT_PATH.exists():
        st.warning("Trained checkpoint not found locally. Run `python train_cnn.py` first to train and generate `models/crop_cnn_model.pt`.")
        st.stop()

    model, classes, device = load_trained_model()
    preprocess = eval_transform()

    tab_predict, tab_metrics = st.tabs(
        ["🔍 Check Fruit Health", "📊 Accuracy, Training Graphs & Confusion Matrix"]
    )

    with tab_predict:
        col_left, col_right = st.columns([1, 1], gap="large")
        with col_left:
            st.subheader("Upload Fruit / Leaf Photo")
            uploaded = st.file_uploader("Choose an image (.jpg / .png)", type=["jpg", "jpeg", "png"])
            sample_path = _pick_sample_image()

            if uploaded is not None:
                image = Image.open(uploaded).convert("RGB")
                caption = "Uploaded Image"
            elif sample_path is not None:
                image = Image.open(sample_path).convert("RGB")
                caption = "Sample Image"
            else:
                image = Image.new("RGB", (128, 128), (60, 140, 70))
                caption = "Placeholder Image"

            st.image(image, caption=caption, width=300)

        with col_right:
            st.subheader("Diagnosis Result")
            tensor = preprocess(image).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]

            top_idx = int(np.argmax(probs))
            raw_label = classes[top_idx]
            confidence = float(probs[top_idx]) * 100.0

            parts = raw_label.split("___")
            fruit = parts[0]
            condition = parts[1].replace("_", " ") if len(parts) > 1 else raw_label

            if condition.lower() == "healthy":
                st.success(f"✅ **HEALTHY** — This **{fruit}** looks healthy! ({confidence:.2f}% confidence)")
            else:
                st.error(
                    f"⚠️ **DISEASED (FAILURE)** — Detected **{condition}** on **{fruit}** ({confidence:.2f}% confidence)"
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Fruit", fruit)
            m2.metric("Status", "Healthy" if condition.lower() == "healthy" else "Diseased")
            m3.metric("Condition", condition)

            top_k = np.argsort(probs)[::-1][:5]
            top_df = pd.DataFrame(
                {
                    "Class": [classes[i].replace("___", " — ").replace("_", " ") for i in top_k],
                    "Probability (%)": [round(float(probs[i]) * 100, 2) for i in top_k],
                }
            ).set_index("Class")
            st.markdown("#### Top 5 Predictions")
            st.bar_chart(top_df)

            tip = config.CARE_RECOMMENDATIONS.get(
                condition,
                "Separate affected produce and apply standard crop care.",
            )
            st.info(f"**Recommended Action:** {tip}")

    with tab_metrics:
        if config.METRICS_JSON_PATH.exists():
            metrics = json.loads(config.METRICS_JSON_PATH.read_text(encoding="utf-8"))
            c1, c2, c3 = st.columns(3)
            c1.metric("Train Accuracy", f"{metrics['train_accuracy'] * 100:.2f}%")
            c2.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
            c3.metric("Total Classes", len(metrics["classes"]))

            st.markdown("### 📈 Epoch-by-Epoch Training Graph")
            hist_df = pd.DataFrame(metrics["history"]).set_index("epoch")
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Train vs Test Accuracy (%)**")
                st.line_chart(hist_df[["train_acc", "val_acc"]])
            with g2:
                st.markdown("**Training Loss**")
                st.line_chart(hist_df[["loss"]])

            st.markdown("### 🧩 Confusion Matrix (Test Set)")
            st.pyplot(render_confusion_matrix(np.array(metrics["confusion_matrix"]), metrics["classes"]))

            st.markdown("### 📋 Per-Class Precision, Recall & F1-Score")
            report = metrics["classification_report"]
            table_rows = [
                {
                    "Class": cls_name.replace("___", " — ").replace("_", " "),
                    "Precision (%)": round(report[cls_name]["precision"] * 100, 2),
                    "Recall (%)": round(report[cls_name]["recall"] * 100, 2),
                    "F1-Score (%)": round(report[cls_name]["f1-score"] * 100, 2),
                    "Support": int(report[cls_name]["support"]),
                }
                for cls_name in metrics["classes"]
                if cls_name in report
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True)


if __name__ == "__main__":
    main()
