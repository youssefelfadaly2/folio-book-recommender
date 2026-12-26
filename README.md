# Folio — AI-Based Personalized Book Recommendation System

**Graduation Thesis Project — Opole University of Technology (Politechnika Opolska)**  
**Field of Study:** Computer Engineering (First-Cycle Studies)  
**Author:** Yousef Elfadaly  
**Supervisor:** Dr. Serhii Lupenko  

---

## Overview

**Folio** is an end-to-end personalized book recommendation web application built in **Python** using **Pandas**, **Scikit-learn**, **TensorFlow / Keras**, **SQLite**, and a lightweight **Starlette + Uvicorn** REST API paired with a responsive Vanilla HTML/CSS/JS web interface.

### Key Engineering Features
1. **Curated Iconic & Contemporary Catalog (`src/data_prep.py`, `src/enrich_modern_books.py`):**
   - Processes the public **Goodbooks-10k** dataset (10,000 raw books, crowd-sourced tags, and 5.98M ratings), removes multi-book boxsets, non-English editions (retaining English and unspecified-language entries), and shelf-noise tags, preserves 8 genuine historical BCE publication years (e.g., *The Odyssey*, *The Art of War*), and selects the **Top 1,400 most-read base books** (`1,385` CF-eligible with `>= 15` ratings).
   - Builds a leak-free per-user 80/20 split (`660,935` active-subset ratings across `6,000` users × `1,385` CF-eligible books; `528,804` train / `132,131` test; `92.05%` sparsity).
   - After offline evaluation, `src/enrich_modern_books.py` expands the serving database with **97 curated contemporary bestsellers (1998–2024)** (*Atomic Habits*, *The Psychology of Money*, *Project Hail Mary*, *The Silent Patient*, *Deep Work*, *Fourth Wing*, *Outlive*, *Educated*, etc.) to **1,497 serving books** and refits the serving Content-Based TF-IDF model (with catalog aggregates).
2. **Three ML Models + Adaptive Hybrid Engine (`src/models/`):**
   - **Content-Based Filtering (`content_based.py`):** Scikit-learn `TfidfVectorizer` (8,000 features) + unseen-scaled Cosine Similarity + Bayesian rating priors (train-only priors on the 1,400-book base catalog during offline evaluation; catalog aggregates on the 1,497-book serving catalog). Handles **User Cold-Start** and **Item Cold-Start** (including all 97 contemporary additions).
   - **Collaborative Filtering (`collaborative_svd.py`):** Scikit-learn `TruncatedSVD` (35 latent factors) with online Ridge regression folding-in for live readers.
   - **Neural Collaborative Filtering (`collaborative_tf.py`):** TensorFlow / Keras GMF + MLP deep architecture over 32-dimensional embeddings with strict pre-centering 90/10 validation split and `EarlyStopping`.
   - **Hybrid Engine & New Genre Explorer (`hybrid.py`):** Adapts weights dynamically using **CF-supported ratings** (`0` ratings -> Cold Start; rated titles outside CF catalog -> Content-Only Fallback; `1–4` CF ratings -> Warm-Up Hybrid; `5+` CF ratings -> Full AI Hybrid: 45% Content + 35% Neural + 20% SVD), enforces strict estimator attribution (never mixing models' predicted ratings or citing 1–2 star dislikes as positive explanation seeds), and breaks filter bubbles via cross-genre discovery.
3. **Authenticated Local Sessions, Strict API Validation & SQLite Integrity (`web_app.py`, `src/database.py`):**
   - Normalized 4-table SQLite schema (`books`, `users`, `user_ratings`, `reading_list`) with `PRAGMA foreign_keys = ON`, explicit connection cleanup, atomic shelf toggles, non-destructive catalog upserts, and versioned `PBKDF2-HMAC-SHA256` password hashing (260,000 iterations for new hashes; legacy 100k verification supported).
   - Signed `HttpOnly`, `SameSite=Lax` session cookies via Starlette `SessionMiddleware` enforcing per-user ownership (`401`/`403`) across private read/write routes, strict native JSON type/range validation (rejecting fractional book IDs, coerced credentials, and invalid genre lists atomically before writing), and session-generation guards in the browser client so delayed responses cannot overwrite newer selections or signed-out guest views.
   - *Deployment scope note:* Folio is configured as a local single-host thesis demonstration (`127.0.0.1`). Public multi-user hosting would additionally require HTTPS-only cookies (`FOLIO_HTTPS_ONLY=1`), CSRF tokens / same-origin checks, and disabling shared demo profiles (`FOLIO_DEMO_MODE=0`).
4. **Consumer-First Reader UI + Opt-In Research Mode (`web/`):**
   - Clean default **Reader Mode** (4 tabs: `For you`, `Catalog`, `New genres`, `My shelf`) with an ambient Spotlight hero, genre chips, sortable & paginated catalog (`Load more`), instant quick search (`/` or `Ctrl+K`, blocked while dialogs are open), and a keyboard focus-trapped **Slide-Over Book Detail Drawer**.
   - One-click **Research mode** switch inside the Reader Menu (a client-side `localStorage` UI preference, not a server permission tier) reveals examiner tools: `Similar` and `Benchmarks` tabs, personalization stage tracker, 5-algorithm selector, Demo Profile Switcher, and explicit `CF est.` / `Rank` score badges.
   - Folio includes keyboard controls, selectable themes (**Light**, **Dark**, and **High-Contrast**), and contrast-checked text and rating controls. Testing covered selected interactions; full WCAG 2.2 conformance has not been evaluated. Note that the page requests Google Fonts and remote book covers when online, with local system fonts and stylized CSS cloth-cover fallbacks when offline.
5. **Unified Leak-Free Offline Evaluation & Real HTTP Benchmarks (`src/evaluate.py`, `src/benchmark_research.py`):**
   - Evaluates 6 rating estimators (including a `User + Item Biases` control) on `132,131` held-out test ratings using clipped `[1, 5]` predictions and train-only content priors.
   - Evaluates Top-K ranking (`K = 3, 5, 10, 20`) from one unclipped raw ranking per reader over **all unseen titles from the 1,385-book CF catalog** (`1,247–1,308` unseen candidates per reader), reporting **Known-User Offline CF** separately from an **Offline Simulation of Warm Profiles Without User-ID Lookup**.
   - Measures single-client local HTTP loopback latency (`100` serial warm GETs per scenario against local Uvicorn on `127.0.0.1`).

---

## Evaluation Benchmarks (Unified Leak-Free Protocol)

### 1. Offline Known-User Comparison (`132,131` Test Ratings | Unseen Titles from `1,385`-Book CF Catalog)

*Rating error uses clipped `[1, 5]` predictions; Top-10 ranking uses unclipped raw scores with ascending `book_id` tie-breaks across 400 sampled test readers (`1,247–1,308` unseen candidates per reader, relevant threshold `>= 4` stars).*

| Model | RMSE (lower) | MAE (lower) | Precision@10 | Recall@10 | NDCG@10 | Reach / 1,385 | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.9818 | 0.7893 | 0.0375 | 0.0270 | 0.0324 | 1.4% | 3.08 |
| User + Item Biases (control) | 0.8908 | 0.7032 | — | — | — | — | — |
| Collaborative (Sklearn SVD) | 0.8679 | 0.6803 | 0.0758 | 0.0560 | 0.1071 | 5.4% | 3.19 |
| Content-Based (TF-IDF) | 0.8628 | 0.6677 | 0.1755 | 0.1226 | 0.2150 | **44.5%** | 2.59 |
| Neural CF (TensorFlow) | 0.8598 | 0.6691 | 0.0790 | 0.0571 | 0.0981 | 25.6% | **4.03** |
| **Hybrid AI System (Known-User)** | **0.8390** | **0.6553** | **0.1930** | **0.1355** | **0.2452** | 34.3% | 2.84 |

### 2. Offline Simulation of Warm Profiles Without User-ID Lookup (`K = 10`)

*Evaluates the same 400 trained readers (`77–138` training ratings each) by omitting their user ID at scoring time and invoking the online Ridge SVD + L2 neural embedding profile path alongside the train-only 1,400-book content model. This simulation tests warm profile scoring without user-ID lookup and does not establish brand-new user generalization.*

| Warm-Profile Scoring Path | Precision@10 | Recall@10 | NDCG@10 | Reach / 1,385 | Genres / Top-10 |
|---|---:|---:|---:|---:|---:|
| Content-Based (TF-IDF, profile) | 0.1755 | 0.1226 | 0.2150 | 44.5% | 2.59 |
| Hybrid AI (warm profile, no user-ID lookup) | 0.1760 | 0.1228 | 0.2237 | 35.5% | 2.76 |

### 3. Single-Client Local HTTP Loopback Latency (`100` Serial Warm GETs per Scenario on `127.0.0.1`)

*Measures full route execution (HTTP + signed session cookie + SQLite + scoring + JSON serialization) via persistent `requests.Session`; excludes cold model startup, TLS, concurrent load, and external cover fetches.*

| Endpoint Scenario | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| Hybrid AI route (`16` books, UI default) | 22.14 | 20.97 | 28.61 |
| Neural Embeddings route (`12` books) | 21.32 | 20.75 | 26.74 |
| Explore New Genres route (`10` books) | 11.30 | 11.33 | 14.06 |
| Cold-Start route (`12` books) | 9.01 | 8.89 | 9.81 |
| Catalog Search route (SQLite) | 7.17 | 6.83 | 9.24 |
| Similar Books route (`10` books) | 5.93 | 5.46 | 7.89 |

---

## Project Structure

```text
book-recommender-thesis/
├── web_app.py                     # Starlette + Uvicorn REST API (SessionMiddleware + ownership auth)
├── web/                           # HTML/CSS/JS frontend (Reader Mode + opt-in Research Mode)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── launch_app.bat                 # 1-click Windows launcher (opens http://127.0.0.1:8501)
├── run_pipeline.py                # Base pipeline: Preprocess -> DB -> Train -> Unified Evaluate
├── requirements.txt               # Lower-bounded runtime & ML Python dependencies
├── data/
│   └── book_recommender.db        # SQLite database (1,497 books + demo personas, FK enforced)
├── models/saved/                  # Pre-trained TF-IDF (1,497), SVD (1,385), and TensorFlow NCF
├── reports/
│   ├── dataset_stats.json         # Catalog curation, BCE/unknown date & 80/20 split statistics
│   ├── evaluation_results.json    # Unified offline known-user + warm-profile + 6-estimator RMSE/MAE
│   ├── research_benchmarks.json   # Unified Top-K sensitivity & real HTTP loopback latency
│   ├── figures/                   # Thesis charts (00–07) & UML/Architecture/ER diagrams (08–11)
│   └── screenshots/               # Verified Reader Mode, Research Mode, Drawer, Benchmarks, themes & mobile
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
    └── test_system.py             # Automated ML edge-case, strict JSON, FK & 2-user HTTP auth tests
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
Enable **Research mode** from the top-right Reader Menu to view algorithm switching, demo profiles, and benchmarks.

### 3. Optional: Retrain Models, Enrich Serving Catalog, Regenerate Benchmarks & Run Tests
```powershell
python src/download_data.py
python run_pipeline.py
python src/enrich_modern_books.py
python src/benchmark_research.py
python src/generate_thesis_diagrams.py
python tests/test_system.py
```
*(Always run `python src/enrich_modern_books.py` after `run_pipeline.py` so the serving `content_based.joblib` aligns with the 1,497-book SQLite catalog.)*

### Seeded Local Demo Accounts (Shared Demo Password: `demo123`)
*New registrations require passwords of at least 8 characters; the 4 seeded local demo accounts use the short local demo password `demo123` (hashed with 260k PBKDF2-HMAC-SHA256) and are intentionally shared for interactive defense demos.*

| Username | Reader Profile | Stage Demonstrated |
|---|---|---|
| `demo_nonfiction` | Laila — Growth, Finance & Science (`20` ratings, incl. 1–2 star dislikes) | Default landing reader (**Full AI Hybrid + Negative Feedback**) |
| `demo_fantasy` | Sarah — Fantasy & Sci-Fi (`20` ratings) | **Full AI Hybrid vs. SVD & Neural Embeddings** |
| `demo_mystery` | Omar — Mystery & Thriller (`3` ratings) | **Warm-Up Hybrid (`1–4` CF ratings)** |
| `demo_new_user` | Yousef — New Reader (`0` ratings) | **Cold-Start Genre Onboarding** |
