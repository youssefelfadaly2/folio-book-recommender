# Folio — AI-Based Personalized Book Recommendation System

**Graduation Thesis Project — Opole University of Technology (Politechnika Opolska)**  
**Field of Study:** Computer Engineering (First-Cycle Studies)  
**Author:** Yousef Elfadaly  
**Supervisor:** Dr. Serhii Lupenko  

---

## Overview

**Folio** is an end-to-end personalized book recommendation web application built in **Python** using **Pandas**, **Scikit-learn**, **TensorFlow / Keras**, **SQLite**, and a lightweight **Starlette + Uvicorn** REST API paired with a responsive, accessible web interface.

### Key Engineering Features
1. **Curated Iconic & Contemporary Catalog (`src/data_prep.py`, `src/enrich_modern_books.py`):**
   - Processes the public **Goodbooks-10k** dataset (10,000 raw books, crowd-sourced tags, and 5.98M ratings), removes multi-book boxsets/non-English editions/shelf-noise tags, preserves genuine historical BCE publication years (8 classics such as *The Odyssey* and *The Art of War*), selects the **Top 1,400 most-read English books**, upgrades Goodreads covers to high resolution (`l/`), and enriches the catalog with **97 contemporary bestsellers (1998–2024)** (*Atomic Habits*, *The Psychology of Money*, *Project Hail Mary*, *The Silent Patient*, *Deep Work*, *Fourth Wing*, *Outlive*, *Educated*, etc.) for a laptop-scale product catalog of **1,497 books**.
   - Builds a leak-free per-user 80/20 split (`660,935` active ratings across `6,000` users × `1,385` CF-eligible books; `528,804` train / `132,131` test; `92.05%` sparsity).
2. **Three ML Models + Adaptive Hybrid Engine (`src/models/`):**
   - **Content-Based Filtering (`content_based.py`):** Scikit-learn `TfidfVectorizer` (8,000 features) + unseen-scaled Cosine Similarity + train-only Bayesian rating priors. Handles **User Cold-Start** and **Item Cold-Start** (including all 97 contemporary additions).
   - **Collaborative Filtering (`collaborative_svd.py`):** Scikit-learn `TruncatedSVD` (35 latent factors) with online Ridge regression folding-in for live readers.
   - **Neural Collaborative Filtering (`collaborative_tf.py`):** TensorFlow / Keras GMF + MLP deep architecture over 32-dimensional embeddings with strict pre-centering 90/10 validation split and `EarlyStopping`.
   - **Hybrid Engine & New Genre Explorer (`hybrid.py`):** Adapts weights dynamically using **CF-supported ratings** (`0` -> Cold Start / Content-Based fallback; `1–4` -> Warm-Up Hybrid; `5+` -> Full AI Hybrid: 45% Content + 35% Neural + 20% SVD), enforces strict estimator attribution (never mixing models' predicted ratings or citing 1–2 star dislikes in explanations), and breaks filter bubbles via cross-genre discovery.
3. **Authenticated Sessions & Relational Integrity (`web_app.py`, `src/database.py`):**
   - Normalized 4-table SQLite schema (`books`, `users`, `user_ratings`, `reading_list`) with `PRAGMA foreign_keys = ON`, non-destructive catalog upserts, and `PBKDF2-HMAC-SHA256` (260,000 iterations) salted password hashing.
   - Signed `HttpOnly`, `SameSite=Lax` session cookies via Starlette `SessionMiddleware` enforcing strict per-user ownership (`401`/`403`) across profiles, ratings, preferences, and shelves, plus strict JSON/integer/enum validation.
4. **Consumer-First UI + Opt-In Research Mode (`web/`):**
   - Clean default **Reader Mode** (4 tabs: `For you`, `Catalog`, `New genres`, `My shelf`) with an ambient Spotlight hero, horizontal genre chips, sortable & paginated catalog (`Load more`), instant quick search (`/`), and a keyboard focus-trapped **Slide-Over Book Detail Drawer**.
   - One-click **Research mode** switch inside the Reader Menu reveals examiner tools: `Similar` and `Benchmarks` tabs, 3-stage adaptation tracker, 5-algorithm selector, Demo Profile Switcher, and explicit `est.` / `rel.` score badges.
   - Designed following **WCAG 2.2** accessibility practices with verified contrast ratios, keyboard navigation, and instant **Light**, **Dark**, and **High-Contrast** themes.
5. **Unified Leak-Free Evaluation & Real HTTP Benchmarks (`src/evaluate.py`, `src/benchmark_research.py`):**
   - Evaluates 6 rating estimators (including a `User + Item Biases` control) on `132,131` held-out test ratings with train-only priors.
   - Evaluates Top-K ranking (`K = 3, 5, 10, 20`) from a single ranking per reader over the **Full Unseen CF Pool (`1,385` books)**, reporting **Offline Known-User CF** and **Live Online Profile Scoring** transparently.
   - Measures real local HTTP loopback latency (`100` serial warm GETs per endpoint against local Uvicorn on `127.0.0.1`).

---

## Evaluation Benchmarks (Unified Full-Pool & Leak-Free Protocol)

### 1. Offline Known-User Comparison (`132,131` Test Ratings | Full CF Pool: All `1,385` Unseen Books)

| Model | RMSE (lower) | MAE (lower) | Precision@10 | Recall@10 | NDCG@10 | Coverage | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.9818 | 0.7893 | 0.0375 | 0.0270 | 0.0324 | 1.4% | 3.08 |
| User + Item Biases (control) | 0.8908 | 0.7032 | — | — | — | — | — |
| Collaborative (Sklearn SVD) | 0.8679 | 0.6803 | 0.0795 | 0.0578 | 0.1127 | 6.1% | 3.27 |
| Content-Based (TF-IDF) | 0.8628 | 0.6677 | 0.1755 | 0.1226 | 0.2150 | **44.5%** | 2.59 |
| Neural CF (TensorFlow) | 0.8598 | 0.6691 | 0.0838 | 0.0594 | 0.1053 | 25.3% | **4.06** |
| **Hybrid AI System (Offline)** | **0.8390** | **0.6553** | **0.1910** | **0.1343** | **0.2439** | 34.5% | 2.84 |

### 2. Live Online Profile Scoring (New/Live Readers Without Pre-Trained User IDs, Full CF Pool K=10)

| Live Runtime Function | Precision@10 | Recall@10 | NDCG@10 | Coverage | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|
| Live Content-Based (TF-IDF) | 0.1755 | 0.1226 | 0.2150 | 44.5% | 2.59 |
| **Live Hybrid AI (Content + Ridge SVD + L2 Neural Embeddings)** | **0.1760** | **0.1228** | **0.2237** | 35.5% | **2.76** |

### 3. Single-Client Local HTTP Loopback Latency (`100` Serial Warm GETs on `127.0.0.1`)

| Endpoint Scenario | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| Hybrid AI (`16` books, UI default) | 19.79 | 19.57 | 21.53 |
| Live Neural Embeddings (`12` books) | 17.36 | 17.15 | 18.79 |
| Explore New Genres (`10` books) | 8.86 | 8.55 | 10.55 |
| Cold-Start (`12` books) | 8.55 | 8.51 | 9.38 |
| Catalog Search (SQLite) | 6.55 | 6.38 | 8.02 |
| Similar Books (`10` books) | 4.64 | 4.56 | 5.26 |

---

## Project Structure

```text
book-recommender-thesis/
├── web_app.py                     # Starlette + Uvicorn REST API (SessionMiddleware + ownership auth)
├── web/                           # Accessible HTML/CSS/JS frontend (Reader Mode + Research Mode)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── launch_app.bat                 # 1-click Windows launcher (opens http://127.0.0.1:8501)
├── run_pipeline.py                # Master pipeline: Preprocess -> DB -> Train -> Unified Evaluate
├── requirements.txt               # Exact runtime & ML Python dependencies
├── data/
│   └── book_recommender.db        # SQLite database (1,497 books + demo personas, FK enforced)
├── models/saved/                  # Pre-trained TF-IDF, SVD, and TensorFlow NCF (.keras + meta)
├── reports/
│   ├── dataset_stats.json         # Honest catalog curation & split statistics
│   ├── evaluation_results.json    # Unified full-pool offline & live ranking + 6-estimator RMSE/MAE
│   ├── research_benchmarks.json   # Unified Top-K sensitivity & real HTTP loopback latency
│   ├── figures/                   # High-resolution thesis charts & UML/ER/Architecture diagrams
│   └── screenshots/               # Verified Reader Mode, Research Mode, Drawer, themes & mobile shots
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
    └── test_system.py             # Automated ML edge-case, FK integrity & 2-user HTTP auth tests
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
Enable **Research mode** from the top-right Reader Menu to access algorithm comparison, demo profile switching, and live benchmarks.

### 3. Optional: Retrain Models, Regenerate Benchmarks & Run Verification Tests
```powershell
python src/download_data.py
python run_pipeline.py
python src/enrich_modern_books.py
python src/benchmark_research.py
python src/generate_thesis_diagrams.py
python tests/test_system.py
```

### Seeded Demo Accounts (Password: `demo123`)
| Username | Reader Profile | Stage Demonstrated |
|---|---|---|
| `demo_nonfiction` | Laila — Growth, Finance & Science (`20` ratings, incl. dislikes) | Default landing reader (**Full AI Hybrid + Negative Feedback**) |
| `demo_fantasy` | Sarah — Fantasy & Sci-Fi (`20` ratings) | **Full AI Hybrid vs. SVD & Neural Embeddings** |
| `demo_mystery` | Omar — Mystery & Thriller (`3` ratings) | **Warm-Up Hybrid (`1–4` ratings)** |
| `demo_new_user` | Yousef — New Reader (`0` ratings) | **Cold-Start Genre Onboarding** |
