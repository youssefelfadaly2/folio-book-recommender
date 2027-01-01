# Folio - Book Recommendation System

Diploma thesis project at Opole University of Technology (Computer Engineering).
Author: Yousef Elfadaly
Supervisor: dr Serhii Lupenko

## About

Folio is a local Python web application that recommends books based on a reader's 1-5 star ratings and selected favorite genres. It uses Goodbooks-10k as the base dataset (1,400 selected books, 1,385 in the collaborative subset, plus 97 modern books added after offline evaluation for a serving catalog of 1,497 books).

## Main Parts

- Data preparation (`src/data_prep.py`, `src/enrich_modern_books.py`): cleans Goodbooks-10k, maps tags to 16 genres, builds the 80/20 per-user split (660,935 ratings across 6,000 users), and adds 97 modern titles for the serving catalog.
- Recommendation models (`src/models/`):
  - `content_based.py`: TF-IDF and cosine similarity (Scikit-learn)
  - `collaborative_svd.py`: TruncatedSVD with online Ridge projection (Scikit-learn)
  - `collaborative_tf.py`: Neural Collaborative Filtering (TensorFlow/Keras)
  - `hybrid.py`: switches weights depending on how many rated books are in the collaborative models, plus item similarity and new-genre discovery.
- Backend and database (`web_app.py`, `src/database.py`): Starlette/Uvicorn REST API with signed session cookies and a 4-table SQLite database (`data/book_recommender.db`).
- Frontend (`web/`): plain HTML, CSS, and JavaScript with Reader Mode and an optional Research Mode toggle in the reader menu.
- Evaluation and tests (`src/evaluate.py`, `src/benchmark_research.py`, `tests/test_system.py`).

## How to Run

On Windows with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe web_app.py --open-browser
```

After `.venv` is created, you can also start the app with `launch_app.bat` and open `http://127.0.0.1:8501`.

The app is intended for local use (`127.0.0.1`).

## Rebuilding Models and Running Tests

Use a separate copy if you want to keep the frozen database and artifacts unchanged:

```powershell
python src/download_data.py
python run_pipeline.py
python src/enrich_modern_books.py
python src/benchmark_research.py
python src/generate_thesis_diagrams.py
python tests/test_system.py
```

Run `src/enrich_modern_books.py` after `run_pipeline.py` so `content_based.joblib` matches the 1,497 books in SQLite.

## Local Demo Accounts

Password for all four demo accounts is `demo123` (new registered accounts require at least 8 characters):

- `demo_nonfiction` (Laila, 20 ratings)
- `demo_fantasy` (Sarah, 20 ratings)
- `demo_mystery` (Omar, 3 ratings)
- `demo_new_user` (Yousef, 0 ratings)

## Main Offline Results (Base Split)

Evaluated on 132,131 held-out test ratings (528,804 train / 132,131 test) and 400 sampled test readers over all unseen books in the 1,385-book collaborative pool:

- Hybrid rating prediction: RMSE 0.8390, MAE 0.6553 (item baseline RMSE 0.9818, user+item biases RMSE 0.8908)
- Known-user Top-10 ranking (Hybrid): Precision@10 0.1930, Recall@10 0.1355, NDCG@10 0.2452 (Content NDCG@10 0.2150)
- Warm-profile Top-10 simulation without user-ID lookup (Hybrid): Precision@10 0.1760, NDCG@10 0.2237
- Local HTTP latency (100 serial warm GETs per scenario on 127.0.0.1): mean 5.93 ms to 22.14 ms
