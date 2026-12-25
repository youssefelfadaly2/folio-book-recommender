"""
Lightweight Python Web Server (Starlette + Uvicorn) for the Book Recommendation System.

Serves:
- Bespoke editorial HTML/CSS/JS frontend from web/
- High-resolution thesis evaluation figures from reports/figures/
- Clean JSON REST API backed by SQLite (BookDatabase) and our ML models
  (Scikit-learn TF-IDF, Scikit-learn TruncatedSVD, TensorFlow/Keras NCF, Hybrid Engine).
"""

from contextlib import asynccontextmanager
import json
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import ALL_GENRES, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.database import BookDatabase
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.hybrid import HybridBookRecommender

WEB_DIR = PROJECT_ROOT / "web"

# ---------------------------------------------------------------------------
# Lazy / Startup Shared Engine State
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {}


def get_engine() -> tuple[BookDatabase, HybridBookRecommender]:
    if "engine" not in _state:
        print("Loading SQLite database & AI models (Scikit-learn TF-IDF, SVD, TensorFlow NCF)...")
        db = BookDatabase()
        books_df = db.get_all_books_df()
        cb_model = ContentBasedRecommender.load(MODELS_DIR / "content_based.joblib")
        svd_model = SVDCollaborativeRecommender.load(MODELS_DIR / "collaborative_svd.joblib")
        tf_model = NeuralCollaborativeRecommender.load(MODELS_DIR)
        engine = HybridBookRecommender(books_df, cb_model, svd_model, tf_model)
        _state["db"] = db
        _state["engine"] = engine
        print("AI recommendation engine ready.")
    return _state["db"], _state["engine"]


def _clean_record(rec: dict) -> dict:
    """Convert numpy/NaN values into JSON-safe native Python types."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = None if np.isnan(v) else float(v)
        elif v != v:  # NaN check
            out[k] = None
        else:
            out[k] = v
    return out


def _read_json(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _user_payload(db: BookDatabase, user: dict) -> dict:
    uid = user["user_id"]
    ratings_dict = db.get_user_ratings_dict(uid)
    reading_ids = sorted(db.get_reading_list_ids(uid))
    w_cb, w_tf, w_svd, mode_label = HybridBookRecommender.get_dynamic_weights(len(ratings_dict))
    return {
        **user,
        "ratings_count": len(ratings_dict),
        "ratings_map": {str(k): v for k, v in ratings_dict.items()},
        "reading_list_ids": reading_ids,
        "ai_mode": {
            "label": mode_label,
            "stage": "cold_start" if len(ratings_dict) == 0 else ("warm_up" if len(ratings_dict) < 5 else "full_hybrid"),
            "weights": {"content": w_cb, "tf_ncf": w_tf, "svd": w_svd},
        },
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
async def index_page(request: Request):
    return FileResponse(WEB_DIR / "index.html")


async def api_bootstrap(request: Request):
    db, _ = get_engine()
    demo_users = []
    for du in db.list_demo_users():
        n_r = len(db.get_user_ratings_dict(du["user_id"]))
        demo_users.append({
            "user_id": du["user_id"],
            "username": du["username"],
            "display_name": du["display_name"],
            "favorite_genres": du["favorite_genres"],
            "ratings_count": n_r,
            "stage": "Cold start" if n_r == 0 else f"{n_r} ratings",
        })

    stats = _read_json(REPORTS_DIR / "dataset_stats.json")
    return JSONResponse({
        "genres": ALL_GENRES,
        "demo_users": demo_users,
        "dataset_stats": stats,
    })


async def api_login(request: Request):
    db, _ = get_engine()
    body = await request.json()
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    user = db.authenticate_user(username, password)
    if not user:
        return JSONResponse({"error": "Invalid username or password. Try demo_fantasy with password demo123."}, status_code=401)
    return JSONResponse({"user": _user_payload(db, user)})


async def api_register(request: Request):
    db, _ = get_engine()
    body = await request.json()
    username = str(body.get("username", "")).strip()
    display_name = str(body.get("display_name", "")).strip()
    password = str(body.get("password", ""))
    favorite_genres = body.get("favorite_genres", [])
    if not isinstance(favorite_genres, list):
        favorite_genres = []
    ok, msg, created = db.register_user(username, display_name, password, favorite_genres)
    if not ok or not created:
        return JSONResponse({"error": msg}, status_code=400)
    return JSONResponse({"message": msg, "user": _user_payload(db, created)})


async def api_get_user(request: Request):
    db, _ = get_engine()
    uid = int(request.path_params["user_id"])
    user = db.get_user_by_id(uid)
    if not user:
        return JSONResponse({"error": "Reader profile not found."}, status_code=404)

    hist_df = db.get_user_ratings_df(uid)
    rl_df = db.get_reading_list_df(uid)
    genre_counts = (
        hist_df["primary_genre"].value_counts().to_dict() if not hist_df.empty else {}
    )
    return JSONResponse({
        "user": _user_payload(db, user),
        "ratings_history": [_clean_record(r) for r in hist_df.to_dict(orient="records")],
        "reading_list": [_clean_record(r) for r in rl_df.to_dict(orient="records")],
        "genre_breakdown": [{"genre": k, "count": int(v)} for k, v in genre_counts.items()],
    })


async def api_update_genres(request: Request):
    db, _ = get_engine()
    uid = int(request.path_params["user_id"])
    body = await request.json()
    genres = [g for g in body.get("favorite_genres", []) if g in ALL_GENRES]
    db.update_favorite_genres(uid, genres)
    user = db.get_user_by_id(uid)
    return JSONResponse({"message": "Genre preferences saved", "user": _user_payload(db, user)})


async def api_upsert_rating(request: Request):
    db, _ = get_engine()
    uid = int(request.path_params["user_id"])
    body = await request.json()
    book_id = int(body["book_id"])
    rating = float(body["rating"])
    if rating < 1 or rating > 5:
        return JSONResponse({"error": "Rating must be between 1 and 5."}, status_code=400)
    db.add_or_update_rating(uid, book_id, rating)
    user = db.get_user_by_id(uid)
    return JSONResponse({"message": "Rating saved", "user": _user_payload(db, user)})


async def api_delete_rating(request: Request):
    db, _ = get_engine()
    uid = int(request.path_params["user_id"])
    book_id = int(request.path_params["book_id"])
    db.delete_rating(uid, book_id)
    user = db.get_user_by_id(uid)
    return JSONResponse({"message": "Rating removed", "user": _user_payload(db, user)})


async def api_toggle_reading_list(request: Request):
    db, _ = get_engine()
    uid = int(request.path_params["user_id"])
    book_id = int(request.path_params["book_id"])
    saved = db.toggle_reading_list(uid, book_id)
    user = db.get_user_by_id(uid)
    return JSONResponse({
        "saved": saved,
        "message": "Saved to shelf" if saved else "Removed from shelf",
        "user": _user_payload(db, user),
    })


async def api_recommendations(request: Request):
    db, engine = get_engine()
    uid = int(request.query_params.get("user_id", 0))
    algorithm = request.query_params.get("algorithm", "hybrid")
    genre = request.query_params.get("genre", "All Genres")
    limit = min(24, max(3, int(request.query_params.get("limit", 13))))

    user = db.get_user_by_id(uid)
    if not user:
        return JSONResponse({"error": "Reader not found."}, status_code=404)

    user_ratings = db.get_user_ratings_dict(uid)
    recs_df, strategy_note = engine.recommend(
        user_ratings=user_ratings,
        favorite_genres=user["favorite_genres"],
        algorithm=algorithm,
        top_n=limit,
        genre_filter=genre,
    )
    books = [_clean_record(r) for r in recs_df.to_dict(orient="records")] if not recs_df.empty else []
    return JSONResponse({
        "strategy_note": strategy_note,
        "algorithm": algorithm,
        "user": _user_payload(db, user),
        "books": books,
    })


async def api_search_books(request: Request):
    db, _ = get_engine()
    q = request.query_params.get("q", "")
    genre = request.query_params.get("genre", "All Genres")
    limit = min(48, max(6, int(request.query_params.get("limit", 24))))
    df = db.search_books(query=q, genre=genre, limit=limit)
    books = [_clean_record(r) for r in df.to_dict(orient="records")] if not df.empty else []
    return JSONResponse({"books": books, "total": len(books)})


async def api_book_detail(request: Request):
    db, engine = get_engine()
    book_id = int(request.path_params["book_id"])
    book = db.get_book_by_id(book_id)
    if not book:
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)
    return JSONResponse({"book": _clean_record(book)})


async def api_similar_books(request: Request):
    _, engine = get_engine()
    book_id = int(request.path_params["book_id"])
    limit = min(16, max(4, int(request.query_params.get("limit", 8))))
    seed = engine.book_lookup.get(book_id)
    if not seed:
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)
    sim_df = engine.recommend_similar_books(book_id, top_n=limit)
    similar = [_clean_record(r) for r in sim_df.to_dict(orient="records")] if not sim_df.empty else []
    seed_out = _clean_record({**seed, "book_id": book_id})
    return JSONResponse({"seed": seed_out, "books": similar})


async def api_explore(request: Request):
    db, engine = get_engine()
    uid = int(request.query_params.get("user_id", 0))
    limit = min(16, max(4, int(request.query_params.get("limit", 9))))
    user = db.get_user_by_id(uid)
    if not user:
        return JSONResponse({"error": "Reader not found."}, status_code=404)

    user_ratings = db.get_user_ratings_dict(uid)
    new_df, discovered = engine.recommend_new_genres(
        user_ratings=user_ratings,
        favorite_genres=user["favorite_genres"],
        top_n=limit,
    )
    known = sorted(
        set(user["favorite_genres"])
        | {engine.book_lookup[b]["primary_genre"] for b in user_ratings if b in engine.book_lookup}
    )
    books = [_clean_record(r) for r in new_df.to_dict(orient="records")] if not new_df.empty else []
    return JSONResponse({
        "known_genres": known,
        "discovered_genres": discovered,
        "books": books,
    })


async def api_evaluation(request: Request):
    stats = _read_json(REPORTS_DIR / "dataset_stats.json")
    eval_res = _read_json(REPORTS_DIR / "evaluation_results.json")
    research_bench = _read_json(REPORTS_DIR / "research_benchmarks.json")

    n_cf = int(stats.get("cf_ratings_count", 0))
    n_test = int(stats.get("test_ratings_count", 0))
    n_base = int(stats.get("catalog_books_count", 1400))
    n_total = int(stats.get("enriched_catalog_books_count", n_base))
    models = eval_res.get("models", {})
    hyb = models.get("Hybrid AI System", {})
    cb = models.get("Content-Based (TF-IDF)", {})
    pop = models.get("Popularity Baseline", {})
    hist = eval_res.get("tf_training_history", {})
    val_rmses = hist.get("val_rmse", [])
    best_val_rmse = min(val_rmses) if val_rmses else 0.0
    best_ep = (val_rmses.index(best_val_rmse) + 1) if val_rmses else 0
    rmse_drop = ((pop.get("rmse", 1.0) - hyb.get("rmse", 1.0)) / max(1e-6, pop.get("rmse", 1.0))) * 100.0

    figures = [
        {
            "file": "01_eda_ratings_and_genres.png",
            "url": "/figures/01_eda_ratings_and_genres.png",
            "title": "Dataset overview: rating distribution and primary genres",
            "caption": f"Distribution of {n_cf:,} active-user ratings (1 to 5 stars) alongside the 12 most frequent genres across the {n_base:,} Goodbooks-10k base books (enriched to {n_total:,} titles with modern bestsellers).",
        },
        {
            "file": "02_tf_training_curve.png",
            "url": "/figures/02_tf_training_curve.png",
            "title": "TensorFlow Neural Collaborative Filtering learning curve",
            "caption": f"Validation RMSE reached its optimum of {best_val_rmse:.4f} at Epoch {best_ep}; EarlyStopping halted training and restored the optimal weights before overfitting.",
        },
        {
            "file": "03_accuracy_comparison.png",
            "url": "/figures/03_accuracy_comparison.png",
            "title": "Rating prediction error: RMSE and MAE across five models",
            "caption": f"Evaluated on {n_test:,} held-out test ratings. The Hybrid AI System achieves the lowest RMSE ({hyb.get('rmse', 0):.4f}) and MAE ({hyb.get('mae', 0):.4f}), reducing RMSE by {rmse_drop:.1f}% over the popularity baseline.",
        },
        {
            "file": "04_ranking_metrics_comparison.png",
            "url": "/figures/04_ranking_metrics_comparison.png",
            "title": "Top-10 ranking quality: Precision@10, Recall@10, and NDCG@10",
            "caption": f"Evaluated across 400 sampled test readers (relevant threshold 4+ stars). Hybrid achieves Recall@10 of {hyb.get('recall_at_10', 0):.3f} and NDCG@10 of {hyb.get('ndcg_at_10', 0):.3f}.",
        },
        {
            "file": "05_coverage_and_diversity.png",
            "url": "/figures/05_coverage_and_diversity.png",
            "title": "Beyond accuracy: catalog coverage and genre diversity",
            "caption": f"Pure Content-Based filtering narrows lists to {cb.get('avg_unique_genres_top10', 0):.2f} genres per Top-10. Blending TensorFlow NCF and SVD expands Hybrid lists to {hyb.get('avg_unique_genres_top10', 0):.2f} genres while maintaining top ranking quality.",
        },
        {
            "file": "06_topk_sensitivity.png",
            "url": "/figures/06_topk_sensitivity.png",
            "title": "Top-K sensitivity analysis (K = 3, 5, 10, 20)",
            "caption": "Evaluating how recommendation list length K affects Precision@K, Recall@K, NDCG@K, and catalog coverage for the Hybrid AI system.",
        },
        {
            "file": "07_api_latency_benchmark.png",
            "url": "/figures/07_api_latency_benchmark.png",
            "title": "REST API response time benchmark (milliseconds)",
            "caption": "Mean and 95th-percentile latency measured over 25 warm HTTP requests per endpoint across Cold-Start, Hybrid AI, TensorFlow NCF, Search, Similar Books, and New Genres.",
        },
    ]
    available_figures = []
    for f in figures:
        fpath = FIGURES_DIR / f["file"]
        if fpath.exists():
            f_copy = dict(f)
            f_copy["url"] = f"{f['url']}?v={int(fpath.stat().st_mtime)}"
            available_figures.append(f_copy)
    return JSONResponse({
        "dataset_stats": stats,
        "evaluation": eval_res,
        "research_benchmarks": research_bench,
        "figures": available_figures,
    })


routes = [
    Route("/", index_page),
    Route("/api/bootstrap", api_bootstrap),
    Route("/api/auth/login", api_login, methods=["POST"]),
    Route("/api/auth/register", api_register, methods=["POST"]),
    Route("/api/user/{user_id:int}", api_get_user),
    Route("/api/user/{user_id:int}/genres", api_update_genres, methods=["PUT"]),
    Route("/api/user/{user_id:int}/ratings", api_upsert_rating, methods=["POST"]),
    Route("/api/user/{user_id:int}/ratings/{book_id:int}", api_delete_rating, methods=["DELETE"]),
    Route("/api/user/{user_id:int}/reading-list/{book_id:int}", api_toggle_reading_list, methods=["POST"]),
    Route("/api/recommendations", api_recommendations),
    Route("/api/books/search", api_search_books),
    Route("/api/books/{book_id:int}", api_book_detail),
    Route("/api/books/{book_id:int}/similar", api_similar_books),
    Route("/api/explore", api_explore),
    Route("/api/evaluation", api_evaluation),
    Mount("/figures", app=StaticFiles(directory=str(FIGURES_DIR)), name="figures"),
    Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
]


@asynccontextmanager
async def lifespan(app: Starlette):
    get_engine()
    yield


app = Starlette(routes=routes, lifespan=lifespan)


def _open_browser_later(url: str) -> None:
    time.sleep(2.2)
    webbrowser.open(url)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Folio Book Recommendation Web App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    if args.open_browser:
        threading.Thread(target=_open_browser_later, args=(f"http://{args.host}:{args.port}",), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
