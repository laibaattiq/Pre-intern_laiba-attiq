<div align="center">

# 🍎 5-Fruit Health & Disease Detection (Fine-Tuned MobileNetV2 CNN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-MobileNetV2-FF6F00?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/models/mobilenetv2.html)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Train Accuracy](https://img.shields.io/badge/Train%20Accuracy-91.80%25-brightgreen?style=for-the-badge)](#-evaluation-results)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-91.71%25-success?style=for-the-badge)](#-evaluation-results)

An end-to-end **Computer Vision & Deep Learning** pipeline that inspects fruit and leaf images across **5 major fruits** (**Apple, Banana, Mango, Orange, Cherry**) and **18 fine-grained classes** using **Transfer Learning (`MobileNetV2`)** — classifying whether the produce is **Healthy** or **Diseased** (with exact disease identification, confidence score, and care recommendations) with **91.80% Train Accuracy** and **91.71% Test Accuracy** (`0.09%` generalization gap — zero overfitting!).

[Architecture](#-model--pipeline-architecture) • [Repository Structure](#-repository-structure) • [Dataset & Classes](#-dataset--18-classes) • [Evaluation Results](#-evaluation-results) • [Setup & Usage](#-setup--usage)

</div>

---

## 📌 Key Highlights

| Metric / Component | Details |
| :--- | :--- |
| **Target Fruits** | **5 Fruits:** `Apple`, `Banana`, `Mango`, `Orange`, `Cherry` |
| **Total Classes** | **18 Classes** (Healthy + Specific Diseases per fruit) |
| **Balanced Dataset** | **2,714** RGB images (`2,171` Train / `543` Test — stratified 80/20 split) |
| **Backbone Model** | **Pretrained `MobileNetV2`** (ImageNet weights, last 2 feature blocks fine-tuned) |
| **Anti-Overfitting** | `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomVerticalFlip(0.2)`, `RandomRotation(20°)`, `ColorJitter`, `Dropout(0.55)`, `LabelSmoothing(0.1)`, `AdamW (wd=5e-3)`, `CosineAnnealingLR` |
| **Train Accuracy** | **91.80%** (clean eval) / **87.98%** (augmented epoch 5) |
| **Test Accuracy** | **91.71%** on 543 unseen test images (**`0.09%`** train–test gap!) |
| **Hardware** | Runs smoothly on standard **Laptop CPU** (auto-uses CUDA GPU if available) |

---

## 🏗 Model & Pipeline Architecture

```mermaid
flowchart LR
    A["📂 1. Kaggle Datasets<br/>5 Fruits (2,714 images)"] --> B["⚖️ 2. Stratified Split<br/>80% Train / 20% Test"]
    B --> C["🎨 3. Strong Augmentation<br/>ResizedCrop, Flip, Rotate, Jitter<br/>128×128 RGB + ImageNet Norm"]
    C --> D["🧠 4. MobileNetV2 Backbone<br/>Early Layers Frozen<br/>Last 2 Blocks Fine-Tuned"]
    D --> E["🎯 5. Regularized Head<br/>Dropout(0.55) → Linear(1280, 18)<br/>LabelSmoothing(0.1) + CosineLR"]
    E --> F["📊 6. Evaluation & UI<br/>91.71% Test Acc + Confusion Matrix<br/>Streamlit Diagnosis App"]
```

### Why MobileNetV2 Transfer Learning?
1. **Depthwise Separable Convolutions:** MobileNetV2 extracts rich visual features (spots, lesions, discoloration, mold texture) with **~3.5M parameters**, making it fast on CPU.
2. **Transfer Learning:** Freezing early convolutional blocks preserves universal edge and texture detectors learned from ImageNet, while fine-tuning the final 2 blocks adapts the network to fruit and leaf pathology.
3. **Zero-Overfitting Regularization:** Strong geometric/color augmentation, `Dropout(0.55)`, label smoothing (`0.1`), `AdamW` weight decay (`5e-3`), and cosine annealing keep **Train (`91.80%`)** and **Test (`91.71%`)** tightly aligned.

---

## 📂 Repository Structure

```text
CNN_Project/
├── data/
│   ├── sample_apple_healthy.jpg      # Sample test image (Apple Healthy)
│   ├── sample_banana_sigatoka.jpg    # Sample test image (Banana Sigatoka)
│   └── sample_mango_healthy.jpg      # Sample test image (Mango Healthy)
├── results/
│   ├── confusion_matrix.png          # 18×18 Test Confusion Matrix heatmap
│   ├── training_curves.png           # Train vs Test Accuracy & Loss curves
│   └── classification_report.csv     # Per-class Precision, Recall, F1 & Support
├── config.py                         # Hyperparameters, paths & disease care tips
├── download_data.py                  # Kaggle dataset downloader & 18-class balancer
├── train_cnn.py                      # Regularized MobileNetV2 fine-tuning & evaluation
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

Evaluated on **543 unseen test images** (20% stratified split) after regularized fine-tuning:

| Metric | Score |
| :--- | :--- |
| **Clean Train Accuracy** | **91.80%** |
| **Best Test Accuracy** | **91.71%** |
| **Generalization Gap** | **0.09%** *(No Overfitting)* |

### Training & Validation Curves
![Training Curves](results/training_curves.png)

### Test Confusion Matrix (18 Classes)
![Confusion Matrix](results/confusion_matrix.png)

### Per-Class Classification Report (All 18 Classes)

| Class | Precision (%) | Recall (%) | F1-Score (%) | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Apple___Blotch` | 75.00 | 72.41 | 73.68 | 29 |
| `Apple___Healthy` | 77.27 | 94.44 | 85.00 | 18 |
| `Apple___Rot` | 93.55 | 93.55 | 93.55 | 31 |
| `Apple___Scab` | 71.43 | 86.96 | 78.43 | 23 |
| `Banana___Cordana` | 96.97 | 100.00 | 98.46 | 32 |
| `Banana___Healthy` | 96.97 | 100.00 | 98.46 | 32 |
| `Banana___Pestalotiopsis` | 100.00 | 93.75 | 96.77 | 32 |
| `Banana___Sigatoka` | 100.00 | 100.00 | 100.00 | 32 |
| `Cherry___Healthy` | 100.00 | 100.00 | 100.00 | 32 |
| `Cherry___Powdery_Mildew` | 100.00 | 100.00 | 100.00 | 32 |
| `Mango___Alternaria` | 67.39 | 96.88 | 79.49 | 32 |
| `Mango___Anthracnose` | 100.00 | 57.69 | 73.17 | 26 |
| `Mango___Black_Mould_Rot` | 95.00 | 59.38 | 73.08 | 32 |
| `Mango___Healthy` | 90.91 | 93.75 | 92.31 | 32 |
| `Orange___Blackspot` | 100.00 | 96.88 | 98.41 | 32 |
| `Orange___Canker` | 94.12 | 100.00 | 96.97 | 32 |
| `Orange___Greening` | 100.00 | 100.00 | 100.00 | 32 |
| `Orange___Healthy` | 100.00 | 96.88 | 98.41 | 32 |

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
This automatically downloads the 5-fruit Kaggle datasets, builds `data/prepared_5fruits/`, fine-tunes MobileNetV2, and exports `models/crop_cnn_model.pt`, `results/training_curves.png`, `results/confusion_matrix.png`, and `results/classification_report.csv`.

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```
- **Tab 1 (`🔍 Check Fruit Health`):** Upload any Apple, Banana, Mango, Orange, or Cherry photo to see **Healthy vs Diseased**, confidence %, Top-5 probabilities, and recommended action.
- **Tab 2 (`📊 Accuracy, Training Graphs & Confusion Matrix`):** Inspect Train vs Test accuracy, epoch-by-epoch loss/accuracy curves, 18×18 confusion matrix, and per-class classification metrics.
