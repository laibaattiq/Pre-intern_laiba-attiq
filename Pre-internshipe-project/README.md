<div align="center">

# 📰 End-to-End News Processing, Entity-Enriched Clustering & RoBERTa Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-RoBERTa--base-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/roberta-base)
[![Gemini API](https://img.shields.io/badge/Google-Gemini%20API-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![spaCy](https://img.shields.io/badge/spaCy-NER-09A3D5?style=for-the-badge&logo=spacy&logoColor=white)](https://spacy.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.01%25-success?style=for-the-badge)](#-evaluation-results)

An end-to-end applied NLP & Machine Learning pipeline that scrapes **151,367** news articles, preprocesses and validates them, balances **100,000** articles across **5 categories**, generates **Gemini API** summaries, extracts **spaCy NER** entities to build **entity-enriched embeddings**, benchmarks **4 clustering algorithms** (**MiniBatch K-Means** at **K = 5**), assigns & validates cluster labels via **Source-Domain Ground Truth + Gemini API**, and fine-tunes **`roberta-base`** to **96.01% test accuracy**.

[Architecture](#-pipeline-architecture) • [Pipeline Phases](#-end-to-end-pipeline) • [Clustering Benchmark](#-phase-7-unsupervised-clustering--gemini-api-labeling) • [Evaluation Results](#-evaluation-results) • [Setup & Usage](#-setup--usage)

</div>

---

## 📌 Key Highlights

| Metric / Milestone | Value |
| :--- | :--- |
| **Raw Scraped Corpus** | **151,367** articles across **31** news sources |
| **Cleaned & Validated** | **151,366** preprocessed → **151,365** schema-validated articles |
| **Balanced Dataset** | **100,000** articles (**20,000** × 5 categories: `Energy`, `Health`, `Politics`, `Sports`, `Technology`) |
| **Summarization** | **≤ 5 sentences** per article via **Gemini API** |
| **Entity-Enriched Embeddings** | `spaCy` (`en_core_web_sm`) NER + `all-MiniLM-L6-v2` (**384-D** L2-normalized) |
| **Clustering Winner** | **MiniBatch K-Means (`K = 5`)** selected over DBSCAN, HDBSCAN & Hierarchical |
| **Classifier (`roberta-base`)** | **96.01% Test Accuracy** (`0.9602` Macro F1) on 10,000 unseen test articles |

---

## 🏗 Pipeline Architecture

```mermaid
flowchart LR
    A["🕷️ 1. Scraping<br/>151,367 articles"] --> B["🧹 2. Preprocessing<br/>151,366 clean"]
    B --> C["✅ 3. Validation<br/>151,365 valid"]
    C --> D["⚖️ 4. Balancing<br/>100,000 (20k × 5)"]
    D --> E["✨ 5. Summarization<br/>Gemini API (≤5 sent.)"]
    E --> F["🧠 6. NER + Embeddings<br/>spaCy + MiniLM (384-D)"]
    F --> G["📊 7. Clustering (K=5)<br/>MiniBatch K-Means + Gemini Labeling"]
    G --> H["🤖 8. Model Training<br/>RoBERTa-base → 96.01% Acc"]
```

---

## 📂 Repository Structure

```text
AI_Project/
├── 01_Data_Analysis/
│   ├── 01_Scraping/                         # RSS & sitemap scrapers (151,367 articles, 31 sources)
│   ├── 02_Preprocessing/                    # Deduplication, cleaning & quality flags (151,366 clean rows)
│   ├── 03_Data_Validation/                  # Schema & rule-based validation (151,365 valid rows)
│   ├── 05_Balanced/                         # Balanced 100k dataset (20,000 per category)
│   ├── 06_Summarization/                    # ≤5-sentence summarization (Gemini API + boilerplate cleaning)
│   └── 07_Validation_Summary/               # Summary vs title+content validation & corrected_summaries_100k.csv
├── 02_Feature_Engineering/
│   ├── 01_NER_Entities/                     # spaCy NER extraction (ORG, PERSON, GPE)
│   └── 02_Embeddings/                       # Entity-enriched 384-D embeddings (all-MiniLM-L6-v2)
├── Machine_Learning/
│   ├── 01_News_Clustering/                  # Clustering notebooks & results (K-Means, HDBSCAN, DBSCAN, Hierarchical)
│   └── 02_Data_Labeling/                    # Cluster labeling, source-domain validation & Gemini relabeling
├── Model_Training/
│   ├── 03_Train-Test_Data/                  # Stratified 80/10/10 split from verified+relabeled 100k (80k / 10k / 10k)
│   ├── 04_Model/                            # RoBERTa-base training, eval & inference pipeline
│   └── 05_Model_Result/                     # Best checkpoint, confusion matrix & test reports (96.01% acc)
├── app.py                                   # Streamlit news classifier app
├── app_transformer.py                       # Transformer inference UI
├── Pipeline_Visualization_Dashboard.html    # Interactive pipeline visualization dashboard
├── requirements.txt
└── README.md
```

---

## 🔄 End-to-End Pipeline

### Phase 1: Data Scraping (`01_Data_Analysis/01_Scraping/`)
- **Objective:** Build a large-scale, multi-domain news corpus from diverse online publications.
- **Implementation:** Combined RSS feed parsing (`feedparser`), XML news sitemaps, HTTP scraping (`requests` + `BeautifulSoup` + `lxml`), and dynamic browser scraping (`Selenium`) with resume/checkpointing support and missing-date recovery (`recover_missing_dates.py`).
- **Coverage:** Collected **151,367** unique articles across **31** sources including *STAT News*, *Wired*, *TechCrunch*, *ClutchPoints*, *GiveMeSport*, *Medical News Today*, *Healthline*, *Canary Media*, *RenewEconomy*, *Carbon Brief*, *Electrek*, *OilPrice*, *PolitiFact*, *Brookings*, and *BBC*.
- **Output:** `scrapped_data.csv` (**151,367** rows, `0` duplicate URLs/titles/contents).

### Phase 2: Data Preprocessing (`01_Data_Analysis/02_Preprocessing/`)
- **Objective:** Clean raw scraped text and remove corrupt, incomplete, or duplicate records.
- **Implementation:** Stripped HTML/boilerplate artifacts, normalized text encoding, flagged missing/short fields, and deduplicated by URL, title, and article content.
- **Quality Audit:** Rejected **1** row (`invalid_or_missing_urls: 1`), flagged **6,229** rows for review.
- **Outputs:** `preprocessed_news.csv` (**151,366** clean rows), `rejected_news.csv`, `quality_flags_report.csv`, `source_quality_report.csv`, and `preprocessing_summary.json`.

### Phase 3: Data Validation (`01_Data_Analysis/03_Data_Validation/`)
- **Objective:** Guarantee schema integrity and strict text/URL quality before downstream NLP tasks.
- **Implementation:** Ran automated schema checks (`schema_valid: true`) and rule-based validation.
- **Results:** **151,365** articles passed validation (`0` warnings, `0` quarantined rows).
- **Outputs:** `validated_news.csv` (**151,365** valid articles), `quarantined_news.csv`, `domain_quality_report.csv`, and `validation_summary.json`.

### Phase 4: Class Balancing (`01_Data_Analysis/05_Balanced/`)
- **Objective:** Eliminate class imbalance bias prior to clustering and supervised model training.
- **Implementation:** Sampled an exact **100,000-article** dataset with **20,000** articles per target domain:
  - ⚡ **Energy:** `20,000`
  - 🏥 **Health:** `20,000`
  - 🏛️ **Politics:** `20,000`
  - ⚽ **Sports:** `20,000`
  - 💻 **Technology:** `20,000`
- **Outputs:** `balanced_100k_news.csv` and `balanced_summary.json`.

### Phase 5: LLM Summarization (`01_Data_Analysis/06_Summarization/`)
- **Objective:** Condense long-form news articles into uniform, high-signal summaries suitable for embeddings and transformer token limits.
- **Implementation:** Used the **Gemini API** (`temperature = 0.2`, `max_tokens = 220`, multi-worker concurrency with `max_retries = 4` and periodic CSV checkpointing every `200` rows) to generate summaries of **≤ 5 sentences** per article, alongside boilerplate cleaning (`clean_boilerplate.py`).
- **Outputs:** `processed_data.csv` (**100,000** non-empty summaries) and `summary.json`.

### Phase 5B: Summary Validation & Correction (`01_Data_Analysis/07_Validation_Summary/`)
- **Objective:** Verify semantic faithfulness of all **100,000** summaries against their original articles (`title + content`) without label leakage.
- **Implementation (`Scripts/validate_title_content_vs_summary.py`):**
  - Encoded `title + content` (`title_content_embeddings.npy`, `100,000 × 384`, `title_content_embeddings_info.json`) and `summary` (`summary_embeddings.npy`, `100,000 × 384`, `summary_embeddings_info.json`) separately using `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized).
  - Computed exact **Cosine Similarity** (`emb(title + content) · emb(summary)`): initially found **95,670** (`95.67%`) `VALID_HIGH` (`>= 0.50`), **2,255** `ACCEPTABLE` (`0.30–0.50`), and **2,075** `LOW_SIMILARITY` (`< 0.30`, mean `0.7858`).
- **Low-Similarity Fix (`Scripts/fix_low_similarity_summaries.py`):**
  - Re-summarized the **2,075** `LOW_SIMILARITY` articles via title-aligned extractive summarization (`fixed_low_similarity_summaries.csv`, mean new similarity **`0.8329`**), boosting overall **`VALID_HIGH`** to **97,706 (`97.71%`)**, **Mean Cosine Similarity** to **`0.8015`** (**Median: `0.8259`**), and reducing `LOW_SIMILARITY` to just **4** articles.
- **Outputs:** `corrected_summaries_100k.csv`, `fixed_low_similarity_summaries.csv`, `title_content_vs_summary_scores.csv`, and `title_content_vs_summary_comparison.json`.

### Phase 6: NER & Entity-Enriched Embeddings (`02_Feature_Engineering/`)
- **Step 6A — Named Entity Recognition (`01_NER_Entities/extract_ner.py`):**
  - Ran `spaCy` (`en_core_web_sm`) across all **100,000** articles to extract key real-world entities (`ORG`, `PERSON`, `GPE`).
  - Coverage: **94,971** articles (`94.97%`) contained at least one entity — `81,172` with `ORG`, `62,818` with `PERSON`, and `51,397` with `GPE`.
  - **Outputs:** `ner_entities.csv` and `ner_summary.json`.
- **Step 6B — Entity-Enriched Embeddings (`02_Embeddings/generate_embeddings.py`):**
  - Combined `title + summary + top NER entities (ORG/PERSON/GPE)` into a single enriched representation.
  - Encoded with `sentence-transformers/all-MiniLM-L6-v2` into **384-dimensional** L2-normalized `float32` vectors (`elapsed_seconds: 543.45s`).
  - **Outputs:** `embeddings.npy` (shape `100000 × 384`), `metadata.csv`, and `summary.json`.

### Phase 7: Unsupervised Clustering & Gemini API Labeling (`Machine_Learning/`)
- **Step 7A — Optimal K Selection (`results/Optimal_K/`):**
  - Evaluated `K = 2` to `10` using the **Elbow Method (Inertia)**, **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Score**.
  - Selected **K = 5** to align with the 5 underlying news domains.
- **Step 7B — 4-Algorithm Benchmark (`results/Final_Comparison/comparison.csv`):**

| Algorithm | Clusters | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz | Noise % | Largest / Smallest Cluster % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **MiniBatch K-Means (Selected)** | **5** | **0.1061** | **3.8564** | **327.05** | **0.0%** | **21.04% / 18.89%** |
| Hierarchical | 5 | 0.1066 | 3.8226 | 326.49 | 0.0% | 21.27% / 18.40% |
| HDBSCAN | 2 | 0.1334 | 3.3261 | 480.21 | 28.93% | 53.08% / 17.99% |
| DBSCAN | 2 | 0.2491 | 2.1434 | 15.65 | 92.73% | 7.08% / 0.20% |

> [!NOTE]
> Density-based methods (`DBSCAN` and `HDBSCAN`) collapsed into 2 clusters and discarded `28.93%–92.73%` of articles as noise. **MiniBatch K-Means (`K = 5`)** produced 5 well-balanced clusters (`18.89%–21.04%` each) with `0.0%` noise and scaled efficiently to 100k articles.

<details>
<summary>📈 View Optimal K Evaluation Table (K = 2 to 10)</summary>

| K | Inertia | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 89,135.38 | 0.0694 | 5.2941 | 347.70 |
| 3 | 86,314.60 | 0.0760 | 4.5946 | 343.13 |
| 4 | 83,903.08 | 0.0937 | 4.2139 | 336.01 |
| **5** | **82,712.53** | **0.0811** | **4.1609** | **291.64** |
| 6 | 81,059.08 | 0.0937 | 4.2583 | 277.54 |
| 7 | 80,272.22 | 0.0958 | 4.4132 | 250.38 |
| 8 | 79,359.13 | 0.0802 | 4.2685 | 234.25 |
| 9 | 78,238.62 | 0.0854 | 4.0413 | 225.29 |
| 10 | 77,761.61 | 0.0829 | 4.2851 | 208.23 |

</details>

- **Step 7C — Cluster Labeling, Validation & Gemini Relabeling (`Machine_Learning/02_Data_Labeling/`):**
  - **Initial Cluster Labeling (`Scripts/label_with_api.py`):** Mapped the 5 `MiniBatch K-Means` clusters (`0–4`) to categories (`Energy`: `18,893`, `Health`: `21,043`, `Technology`: `19,332`, `Sports`: `19,843`, `Politics`: `20,889`) in `Results/labeled_100k.csv` (`mean_centroid_similarity: 0.4276`).
  - **Source-Domain Validation (`Scripts/validate_labels.py`):** Validated all **100,000** labels against source-domain ground truth (`87.51%` alignment), splitting into `Results/correctly_labeled.csv` (**87,514** verified) and `Results/mislabeled_data.csv` (**12,486** borderline/mislabeled).
  - **Gemini API Relabeling (`Scripts/relabel_mislabeled.py`):** Re-labeled all **12,486** mislabeled articles using `gemini-3.1-flash-lite` (`100%` relabeled, `mean_api_confidence: 0.8601`) into `Results/relabeled_mislabeled_data.csv` (`Metadata/relabeling_report.json`).

### Phase 8: Model Training — `roberta-base` (`Model_Training/`)
- **Stratified Split (`03_Train-Test_Data/`):** **80 / 10 / 10** split (`80,000` train / `10,000` validation / `10,000` test) built from the combined **100,000** verified + Gemini-relabeled dataset (`Health: 21,251`, `Politics: 20,333`, `Sports: 20,122`, `Energy: 20,034`, `Technology: 18,260`).
- **Training Configuration (`04_Model/config.json`):**
  - **Model:** `roberta-base` (Encoder Transformer with Sequence Classification Head, `5` labels)
  - **Input Format:** `title + summary` (token-pair encoding, `max_length = 192`)
  - **Optimizer & Scheduler:** `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`, `linear_schedule_with_warmup`, `warmup_ratio = 0.1`, `max_grad_norm = 1.0`)
  - **Loss Function:** `CrossEntropyLoss` (`label_smoothing = 0.05`)
  - **Batch Size & Selection:** `64` (train) / `128` (eval), best checkpoint selected by `val_macro_f1` (Best Epoch: `4`)

---

## 📊 Evaluation Results

### Training & Validation Progress (`Model_Training/05_Model_Result/`)
- **Training Samples:** `80,000` | **Validation Samples:** `10,000` | **Test Samples:** `10,000`

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.4568 | 0.1677 | 94.44% | 0.9444 |
| 2 | 0.3109 | 0.1417 | 95.76% | 0.9576 |
| 3 | 0.2795 | 0.1449 | 95.51% | 0.9552 |
| **4 (Best)** | **0.2555** | **0.1444** | **95.92%** | **0.9592** |

### `roberta-base` Test Report (`Model_Training/05_Model_Result/test_report.txt`)
- **Test Samples:** `10,000` | **Test Loss:** `0.1418`
- **Test Accuracy:** **96.01%** (`0.9601`)
- **Macro F1:** **0.9602** | **Weighted Precision:** `0.9600` | **Weighted Recall:** `0.9601` | **Weighted F1:** `0.9600`

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| ⚡ **Energy** | 0.9564 | 0.9635 | 0.9599 | 1,889 |
| 🏥 **Health** | 0.9578 | 0.9601 | 0.9589 | 2,104 |
| 🏛️ **Politics** | 0.9518 | 0.9349 | 0.9433 | 2,089 |
| ⚽ **Sports** | 0.9840 | 0.9919 | 0.9880 | 1,985 |
| 💻 **Technology** | 0.9504 | 0.9514 | 0.9509 | 1,933 |

---

## 🖼️ Pipeline Visualizations & Results

### 1. Optimal K Selection (Elbow Curve & Silhouette Scores)
| Elbow Curve (`K = 2..10`) | Silhouette Scores (`K = 2..10`) |
| :---: | :---: |
| ![Elbow Curve](Machine_Learning/01_News_Clustering/results/Optimal_K/elbow_curve.png) | ![Silhouette Scores](Machine_Learning/01_News_Clustering/results/Optimal_K/silhouette_scores.png) |

### 2. 4-Algorithm Clustering Comparison & RoBERTa-base Confusion Matrix
| Clustering Comparison | RoBERTa-base Confusion Matrix (`96.01%`) |
| :---: | :---: |
| ![Clustering Comparison](Machine_Learning/01_News_Clustering/results/Final_Comparison/comparison_visualization.png) | ![Confusion Matrix](Model_Training/05_Model_Result/confusion_matrix.png) |

### 3. Interactive Dashboard & Streamlit Web App
- **Interactive Pipeline Dashboard:** Open [`Pipeline_Visualization_Dashboard.html`](Pipeline_Visualization_Dashboard.html) locally in any browser (or enable **GitHub Pages** on `main` branch to view it live).
- **Live News Classifier App (`app.py`):**
  ```bash
  streamlit run app.py
  ```

---

## 🚀 Setup & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure API Keys
Create a `.env` file in the root directory (ensure `.env` is in `.gitignore` before pushing to GitHub):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the Pipeline
```bash
# Phase 1: Scrape articles
python 01_Data_Analysis/01_Scraping/Scripts/main.py

# Phase 5: Summarize balanced dataset
python 01_Data_Analysis/06_Summarization/Scripts/summarizer.py

# Phase 6: Extract NER & generate entity-enriched embeddings
python 02_Feature_Engineering/01_NER_Entities/Scripts/extract_ner.py
python 02_Feature_Engineering/02_Embeddings/Scripts/generate_embeddings.py

# Phase 7: Cluster labeling, source-domain validation & Gemini relabeling
python Machine_Learning/02_Data_Labeling/Scripts/label_with_api.py
python Machine_Learning/02_Data_Labeling/Scripts/validate_labels.py
python Machine_Learning/02_Data_Labeling/Scripts/relabel_mislabeled.py

# Phase 8: Train & evaluate RoBERTa-base
python Model_Training/04_Model/main.py --mode all
```

### 4. Single-Article Inference
```bash
python Model_Training/04_Model/test.py \
  --title "Solar Grid Capacity Reaches Record High" \
  --summary "Utility-scale solar installations surged this quarter, lowering wholesale electricity prices across regional grids."
```
