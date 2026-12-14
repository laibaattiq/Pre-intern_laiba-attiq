<div align="center">

# 🍎 5-Fruit Health & Disease Detection (Fine-Tuned MobileNetV2 CNN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-MobileNetV2-FF6F00?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/models/mobilenetv2.html)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Train Accuracy](https://img.shields.io/badge/Train%20Accuracy-99.12%25-brightgreen?style=for-the-badge)](#-evaluation-results)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-93.37%25-success?style=for-the-badge)](#-evaluation-results)

An end-to-end **Computer Vision & Deep Learning** pipeline that inspects fruit and leaf images across **5 major fruits** (**Apple, Banana, Mango, Orange, Cherry**) and **18 fine-grained classes** using **Transfer Learning (`MobileNetV2`)** — classifying whether the produce is **Healthy** or **Diseased** (with exact disease identification, confidence score, and care recommendations) at **93.37% test accuracy** on CPU without requiring a dedicated GPU.

[Architecture](#-model--pipeline-architecture) • [Repository Structure](#-repository-structure) • [Dataset & Classes](#-dataset--18-classes) • [Evaluation Results](#-evaluation-results) • [Setup & Usage](#-setup--usage)

</div>

---

## 📌 Key Highlights

| Metric / Component | Details |
| :--- | :--- |
| **Target Fruits** | **5 Fruits:** `Apple`, `Banana`, `Mango`, `Orange`, `Cherry` |
| **Total Classes** | **18 Classes** (Healthy + Specific Diseases per fruit) |
| **Balanced Dataset** | **2,714** RGB images (`2,171` Train / `543` Test — stratified 80/20 split) |
| **Backbone Model** | **Pretrained `MobileNetV2`** (ImageNet weights, last 3 feature blocks fine-tuned) |
| **Regularization** | `RandomHorizontalFlip`, `RandomRotation(15°)`, `ColorJitter`, `Dropout(0.4)`, `LabelSmoothing(0.05)`, `AdamW (wd=1e-3)` |
| **Train Accuracy** | **99.12%** (clean eval) / **97.33%** (augmented epoch 10) |
| **Test Accuracy** | **93.37%** (`0.93` Macro F1 across 543 unseen test images) |
| **Hardware** | Runs smoothly on standard **Laptop CPU** (auto-uses CUDA GPU if available) |

---

## 🏗 Model & Pipeline Architecture

```mermaid
flowchart LR
    A["📂 1. Kaggle Datasets<br/>5 Fruits (2,714 images)"] --> B["⚖️ 2. Stratified Split<br/>80% Train / 20% Test"]
    B --> C["🎨 3. Augmentation<br/>Flip, Rotate, ColorJitter<br/>128×128 RGB + ImageNet Norm"]
    C --> D["🧠 4. MobileNetV2 Backbone<br/>Early Layers Frozen<br/>Last 3 Blocks Fine-Tuned"]
    D --> E["🎯 5. Classifier Head<br/>Dropout(0.4) → Linear(1280, 18)"]
    E --> F["📊 6. Evaluation & UI<br/>93.37% Test Acc + Confusion Matrix<br/>Streamlit Diagnosis App"]
```

### Why MobileNetV2 Transfer Learning?
1. **Depthwise Separable Convolutions:** MobileNetV2 extracts rich visual features (spots, lesions, discoloration, mold texture) with **~3.5M parameters**, making it fast on CPU.
2. **Transfer Learning:** Freezing early convolutional blocks preserves universal edge and texture detectors learned from ImageNet, while fine-tuning the final 3 blocks adapts the network to fruit and leaf pathology.
3. **Anti-Overfitting Design:** Combining geometric/color augmentation (`train_transform`), `Dropout(0.4)`, label smoothing (`0.05`), and `AdamW` weight decay (`1e-3`) prevents memorization and achieves **93.37%** generalization on unseen test images.

---

## 📂 Repository Structure

```text
CNN_Project/
├── data/
│   ├── sample_apple_healthy.jpg      # Sample test image (Apple Healthy)
│   ├── sample_banana_sigatoka.jpg    # Sample test image (Banana Sigatoka)
│   └── sample_mango_healthy.jpg      # Sample test image (Mango Healthy)
├── config.py                         # Hyperparameters, paths & disease care tips
├── download_data.py                  # Kaggle dataset downloader & 18-class balancer
├── train_cnn.py                      # MobileNetV2 fine-tuning, evaluation & metrics export
├── app.py                            # Streamlit web app (Live Diagnosis + Graphs + CM)
└── README.md                         # Project documentation & architecture
```

---

## 🍓 Dataset & 18 Classes

Datasets are fetched automatically via `kagglehub` (`download_data.py`) and balanced up to `160` images per class:

| Fruit | Kaggle Source | Classes Included |
| :--- | :--- | :--- |
| **🍎 Apple** | `kaivalyashah/apple-disease-detection` | `Healthy` (91), `Blotch` (146), `Rot` (152), `Scab` (113) |
| **🍌 Banana** | `shifatearman/bananalsd` | `Healthy` (160), `Cordana` (160), `Pestalotiopsis` (160), `Sigatoka` (160) |
| **🥭 Mango** | `warcoder/mangofruitdds` | `Healthy` (160), `Alternaria` (160), `Anthracnose` (132), `Black Mould Rot` (160) |
| **🍊 Orange** | `jonathansilva2020/orange-diseases-dataset` | `Healthy` (160), `Blackspot` (160), `Canker` (160), `Greening` (160) |
| **🍒 Cherry** | `mohitsingh1804/plantvillage` | `Healthy` (160), `Powdery Mildew` (160) |

---

## 📊 Evaluation Results

Evaluated on **543 unseen test images** (20% stratified split) after 10 epochs of fine-tuning:

| Metric | Score |
| :--- | :--- |
| **Final Train Accuracy** | **99.12%** |
| **Best Test Accuracy** | **93.37%** |
| **Macro Avg F1-Score** | **0.93** |
| **Weighted Avg F1-Score** | **0.93** |

### Highlights by Fruit
- **Banana (4 classes):** `100%` Precision, Recall & F1-Score
- **Cherry (2 classes):** `100%` Precision, Recall & F1-Score
- **Orange (4 classes):** `97% – 100%` Precision & Recall
- **Mango (4 classes):** `96%` F1-Score on `Healthy`, `78% – 89%` on rot/blight variants
- **Apple (4 classes):** `77% – 86%` F1-Score across `Healthy`, `Blotch`, `Rot`, `Scab`

---

## 🚀 Setup & Usage

### 1. Install Dependencies
```bash
pip install torch torchvision scikit-learn pillow matplotlib pandas streamlit kagglehub
```

### 2. Download Dataset & Fine-Tune the CNN
```bash
python train_cnn.py
```
This automatically downloads the 5-fruit Kaggle datasets, builds `data/prepared_5fruits/`, fine-tunes MobileNetV2 for 10 epochs, and saves `models/crop_cnn_model.pt` and `models/metrics.json`.

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```
- **Tab 1 (`🔍 Check Fruit Health`):** Upload any Apple, Banana, Mango, Orange, or Cherry photo to see **Healthy vs Diseased**, confidence %, Top-5 probabilities, and recommended action.
- **Tab 2 (`📊 Accuracy, Training Graphs & Confusion Matrix`):** Inspect Train vs Test accuracy, epoch-by-epoch loss/accuracy curves, 18×18 confusion matrix, and per-class classification metrics.
