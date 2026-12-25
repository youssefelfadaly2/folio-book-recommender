# Folio — AI-Based Personalized Book Recommendation System

**Graduation Thesis Project — Opole University of Technology (Politechnika Opolska)**  
**Field of Study:** Computer Engineering (First-Cycle Studies)  
**Author:** Yousef Elfadaly (Index No.: `105838`)  
**Supervisor:** Dr. Serhii Lupenko  

---

## Overview

**Folio** is a modern, end-to-end personalized book recommendation web application built in **Python** using **Pandas**, **Scikit-learn**, **TensorFlow / Keras**, **SQLite**, and a lightweight **Starlette + Uvicorn** REST API paired with a responsive, WCAG 2.2 accessible web interface.

### Key Features
1. **Curated Iconic & Modern Catalog (`src/data_prep.py`, `src/enrich_modern_books.py`):**
   - Processes the public **Goodbooks-10k** dataset (10,000 raw books + crowd-sourced tags + 5.98M ratings), removes multi-book boxsets/non-English editions/shelf-noise tags, selects the **Top 1,400 most-read English books**, upgrades Goodreads covers to high resolution (`l/`), and enriches the catalog with **97 modern global bestsellers (2014–2025)** (*Atomic Habits*, *The Psychology of Money*, *Project Hail Mary*, *The Silent Patient*, *Deep Work*, *Fourth Wing*, *Outlive*, *Educated*, etc.) for a curated catalog of **1,497 iconic & modern books**.
   - Creates a dense, leak-free per-user 80/20 split (`660,935` active ratings across `6,000` users × `1,385` books; `528,804` train / `132,131` test; `92.05%` sparsity).
2. **Three ML Models + Dynamic Hybrid Engine (`src/models/`):**
   - **Content-Based Filtering (`content_based.py`):** Scikit-learn `TfidfVectorizer` (8,000 features) + Cosine Similarity + Bayesian/popularity quality scoring. Solves **User Cold-Start** and **Item Cold-Start**.
   - **Collaborative Filtering (`collaborative_svd.py`):** Scikit-learn `TruncatedSVD` (35 latent factors) with online Ridge folding-in for real-time live users.
   - **Neural Collaborative Filtering (`collaborative_tf.py`):** TensorFlow / Keras GMF + MLP deep architecture over 32-dimensional user/book embeddings with `EarlyStopping`.
   - **Hybrid Engine & New Genre Explorer (`hybrid.py`):** Adapts weights dynamically by rating count (`0` ratings -> Cold Start; `1–4` -> Warm-Up Hybrid; `5+` -> Full AI Hybrid: 45% Content + 35% TensorFlow NCF + 20% SVD), normalizes unrated candidate scores cleanly, and breaks filter bubbles via cross-genre bridge discovery.
3. **Dynamic SQLite Database (`src/database.py`):**
   - Normalized 4-table schema (`books`, `users`, `user_ratings`, `reading_list`) with `PBKDF2-HMAC-SHA256` salted password hashing and instant live rating updates.
4. **Modern Accessible Web UI (`web_app.py`, `web/`):**
   - Clean 2026 consumer book-discovery design with ambient spotlight hero, horizontal genre chips, 5-column HD cover shelf, interactive **Slide-Over Book Detail Drawer**, instant quick search (`/`), responsive mobile layout, and **WCAG 2.2** accessibility modes (**Light**, **Dark**, and **High-Contrast AAA**).
5. **Reproducible Evaluation & Research Benchmarks (`src/evaluate.py`, `src/benchmark_research.py`):**
   - Full 5-model offline comparison (`RMSE`, `MAE`, `Precision@10`, `Recall@10`, `NDCG@10`, `Catalog Coverage`, `Genre Diversity`), **Top-K Sensitivity Analysis** (`K = 3, 5, 10, 20`), and **REST API Latency Benchmarks** (< 25 ms P95 across all endpoints).

---

## Offline Benchmark Summary (132,131 Held-Out Test Ratings)

| Model | RMSE (lower) | MAE (lower) | Precision@10 | Recall@10 | NDCG@10 | Coverage | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.9818 | 0.7893 | 0.2530 | 0.1799 | 0.2777 | 16.39% | 5.27 |
| Collaborative (Sklearn SVD) | 0.8679 | 0.6803 | 0.2848 | 0.2017 | 0.3349 | 21.59% | 5.29 |
| Content-Based (TF-IDF) | 0.8670 | 0.6711 | 0.5125 | 0.3563 | 0.5730 | 59.49% | 3.45 |
| Neural CF (TensorFlow) | 0.8593 | 0.6691 | 0.3200 | 0.2235 | 0.3609 | 48.30% | 5.12 |
| **Hybrid AI System** | **0.8398** | **0.6562** | **0.4952** | **0.3458** | **0.5643** | **49.96%** | **3.95** |

---

## Project Structure

```text
book-recommender-thesis/
├── web_app.py                     # Starlette + Uvicorn REST API serving Folio UI
├── web/                           # Modern WCAG 2.2 HTML/CSS/JS frontend (Light / Dark / Contrast)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── app.py                         # Alternative Streamlit prototype interface
├── launch_app.bat                 # 1-click Windows launcher (opens http://127.0.0.1:8501)
├── run_pipeline.py                # Master pipeline: Preprocess -> DB -> Train -> Evaluate
├── requirements.txt               # Python dependencies
├── data/
│   └── book_recommender.db        # SQLite database (1,497 iconic & modern books + demo profiles)
├── models/saved/                  # Pre-trained TF-IDF, SVD, and TensorFlow NCF (.keras) artifacts
├── reports/
│   ├── dataset_stats.json         # Dataset curation & preprocessing statistics
│   ├── evaluation_results.json    # 5-model offline evaluation metrics
│   ├── research_benchmarks.json   # Top-K sensitivity & API latency measurements
│   ├── figures/                   # High-resolution thesis charts & UML/ER/Architecture diagrams
│   └── screenshots/               # Desktop, Book Drawer, mobile, and WCAG theme screenshots
├── src/
│   ├── config.py
│   ├── download_data.py
│   ├── data_prep.py
│   ├── enrich_modern_books.py
│   ├── database.py
│   ├── evaluate.py
│   ├── benchmark_research.py
│   ├── generate_thesis_diagrams.py
│   └── models/
│       ├── content_based.py
│       ├── collaborative_svd.py
│       ├── collaborative_tf.py
│       └── hybrid.py
└── tests/
    └── test_system.py             # End-to-end automated verification tests
```

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch Folio Web App (Uses Included Pre-Trained Models & SQLite DB)
```powershell
python web_app.py --open-browser
```
Or double-click **`launch_app.bat`** on Windows and open **`http://127.0.0.1:8501`**.

### 3. Optional: Retrain Models & Regenerate Benchmarks from Scratch
```powershell
python src/download_data.py
python run_pipeline.py
python src/enrich_modern_books.py
python src/benchmark_research.py
python src/generate_thesis_diagrams.py
python tests/test_system.py
```

### Demo Accounts (Password: `demo123`)
| Username | Role | Purpose in Demo |
|---|---|---|
| `demo_nonfiction` | Laila — Growth, Finance & Science (20 ratings) | Default landing reader (**Full AI Hybrid + Modern Bestsellers**) |
| `demo_fantasy` | Sarah — Modern Fiction & Sci-Fi (20 ratings) | Demonstrates **Hybrid + TensorFlow Neural CF** |
| `demo_mystery` | Omar — Thrillers & Mystery (20 ratings) | Demonstrates **Collaborative Patterns & Similar Books** |
| `demo_new_user` | Yousef — New Reader (0 ratings) | Demonstrates **Cold-Start Onboarding Solution** |
