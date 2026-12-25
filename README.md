# Folio — AI-Based Personalized Book Recommendation System

**Graduation Thesis Project — Opole University of Technology (Politechnika Opolska)**  
**Faculty:** Faculty of Computer Science  
**Author:** Yousef Elfadaly (Index No.: `105838`)  
**Supervisor:** Dr. Serhii Lupenko  

---

## Overview

**Folio** is an end-to-end personalized book recommendation system built in **Python** using **Pandas**, **Scikit-learn**, **TensorFlow / Keras**, **SQLite**, and a lightweight **Starlette + Uvicorn** web server with an accessible HTML/CSS/JS frontend.

### Key Features
1. **Data Cleaning & Genre Engineering (`src/data_prep.py`, `src/enrich_modern_books.py`):**
   - Processes the public **Goodbooks-10k** dataset (10,000 books + crowd-sourced tags + 5.98M raw user ratings), filters shelf-noise tags (`to-read`, `owned`), maps tags to 16 canonical literary genres, creates a leak-free per-user 80/20 split (`741,336` train / `185,401` test), and enriches the catalog with 55 modern bestsellers (2014–2025) for a total of **10,055 books**.
2. **Three ML Models + Dynamic Hybrid Engine (`src/models/`):**
   - **Content-Based Filtering (`content_based.py`):** Scikit-learn `TfidfVectorizer` (8,000 features) + Cosine Similarity + Bayesian weighted rating. Solves **User Cold-Start** and **Item Cold-Start**.
   - **Collaborative Filtering (`collaborative_svd.py`):** Scikit-learn `TruncatedSVD` (35 latent factors) with online Ridge folding-in for real-time live users.
   - **Neural Collaborative Filtering (`collaborative_tf.py`):** TensorFlow / Keras GMF + MLP deep architecture over 32-dimensional user/book embeddings with `EarlyStopping`.
   - **Hybrid Engine & New Genre Explorer (`hybrid.py`):** Adapts weights dynamically by rating count (`0` ratings -> Cold Start; `1–4` -> Warm-Up Hybrid; `5+` -> Full AI Hybrid: 45% Content + 35% TensorFlow NCF + 20% SVD) and breaks filter bubbles via cross-genre discovery.
3. **Dynamic SQLite Database (`src/database.py`):**
   - Normalized 4-table schema (`books`, `users`, `user_ratings`, `reading_list`) with `PBKDF2-HMAC-SHA256` salted password hashing and instant live rating updates.
4. **Accessible Editorial Web UI (`web_app.py`, `web/`):**
   - 6 interactive views (*For you*, *Browse catalog*, *Similar books*, *New genres*, *My shelf*, *Model results*), custom Folio logo/favicon, responsive desktop & mobile layout, and **WCAG 2.2** accessibility modes (**Light**, **Dark**, and **High-Contrast AAA**).
5. **Reproducible Evaluation & Research Benchmarks (`src/evaluate.py`, `src/benchmark_research.py`):**
   - Full offline comparison of 5 models (`RMSE`, `MAE`, `Precision@10`, `Recall@10`, `NDCG@10`, `Catalog Coverage`, `Genre Diversity`), **Top-K Sensitivity Analysis** (`K = 3, 5, 10, 20`), and **REST API Latency Benchmarks** (< 29 ms P95 across all endpoints).

---

## Offline Benchmark Summary (185,401 Held-Out Test Ratings)

| Model | RMSE (lower) | MAE (lower) | Precision@10 | Recall@10 | NDCG@10 | Coverage | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.9663 | 0.7772 | 0.3165 | 0.1536 | 0.3310 | 12.77% | 5.75 |
| Collaborative (Sklearn SVD) | 0.8462 | 0.6621 | 0.3545 | 0.1711 | 0.3893 | 13.53% | 5.71 |
| Neural CF (TensorFlow) | 0.8406 | 0.6531 | 0.4025 | 0.1988 | 0.4384 | 21.50% | 5.52 |
| Content-Based (TF-IDF) | 0.8274 | 0.6336 | 0.6367 | 0.3085 | 0.6670 | 28.69% | 3.08 |
| **Hybrid AI System** | **0.8129** | **0.6316** | **0.6358** | **0.3096** | **0.6800** | **23.79%** | **3.74** |

---

## Project Structure

```text
book-recommender-thesis/
├── web_app.py                     # Starlette + Uvicorn REST API serving Folio UI
├── web/                           # Accessible HTML/CSS/JS frontend (Light / Dark / High-Contrast)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── app.py                         # Alternative Streamlit prototype interface
├── launch_app.bat                 # 1-click Windows launcher (opens http://127.0.0.1:8501)
├── run_pipeline.py                # Master pipeline: Preprocess -> DB -> Train -> Evaluate
├── requirements.txt               # Python dependencies
├── data/
│   └── book_recommender.db        # SQLite database (10,055 books + demo profiles)
├── models/saved/                  # Pre-trained TF-IDF, SVD, and TensorFlow NCF (.keras) artifacts
├── reports/
│   ├── dataset_stats.json         # Dataset preprocessing statistics
│   ├── evaluation_results.json    # 5-model offline evaluation results
│   ├── research_benchmarks.json   # Top-K sensitivity & API latency measurements
│   ├── figures/                   # High-resolution thesis charts & UML/ER/Architecture diagrams
│   └── screenshots/               # Desktop, mobile, and WCAG theme screenshots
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
| `demo_new_user` | New Reader (0 ratings) | Demonstrates **Cold-Start Solution** |
| `demo_fantasy` | Fantasy & Sci-Fi Reader (35 ratings) | Demonstrates **Full AI Hybrid + Neural CF** |
| `demo_mystery` | Mystery & Thriller Reader (35 ratings) | Demonstrates **Collaborative Patterns** |
| `demo_nonfiction` | Psychology & Science Reader (35 ratings) | Demonstrates **New Genre Exploration** |
