"""
Lightweight Python Web Server (Starlette + Uvicorn) for the Folio Book Recommendation System.

Provides:
- Signed HttpOnly session authentication (Starlette SessionMiddleware) with strict
  per-user ownership enforcement across profiles, preferences, ratings, and shelves.
- Strict API input validation and clean JSON error responses (400 / 401 / 403 / 404).
- Non-blocking request execution via Starlette's worker threadpool.
- Clean REST API backed by SQLite (BookDatabase with PRAGMA foreign_keys=ON) and the
  Hybrid ML Engine (Scikit-learn TF-IDF, TruncatedSVD + Ridge, TensorFlow/Keras NCF).
"""

from contextlib import asynccontextmanager
import json
import logging
import math
import os
import secrets
import sqlite3
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import ALL_GENRES, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.database import BookDatabase, DEMO_USERNAMES
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.hybrid import HybridBookRecommender

logger = logging.getLogger("folio")
WEB_DIR = PROJECT_ROOT / "web"
ALLOWED_ALGORITHMS = {"hybrid", "tf_ncf", "svd", "content", "popular"}
ALLOWED_SORTS = {"popular", "rating", "newest"}
DEMO_MODE = os.environ.get("FOLIO_DEMO_MODE", "1").strip().lower() not in ("0", "false", "no")


def _load_or_create_session_secret() -> str:
    """Read session secret from environment or auto-generate an ignored local secret file."""
    env_secret = os.environ.get("FOLIO_SESSION_SECRET", "").strip()
    if len(env_secret) >= 32:
        return env_secret
    secret_path = PROJECT_ROOT / ".session_secret"
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    generated = secrets.token_hex(32)
    try:
        secret_path.write_text(generated, encoding="utf-8")
    except OSError:
        pass
    return generated


# ---------------------------------------------------------------------------
# Shared Engine State & Startup Consistency Check
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {}


def get_engine() -> tuple[BookDatabase, HybridBookRecommender]:
    if "engine" not in _state:
        required_artifacts = [
            (MODELS_DIR / "content_based.joblib", "Run: python src/enrich_modern_books.py"),
            (MODELS_DIR / "collaborative_svd.joblib", "Run: python run_pipeline.py"),
            (MODELS_DIR / "ncf_model.keras", "Run: python run_pipeline.py"),
            (MODELS_DIR / "ncf_meta.joblib", "Run: python run_pipeline.py"),
        ]
        for artifact_path, hint in required_artifacts:
            if not artifact_path.exists():
                raise RuntimeError(f"Missing required artifact: {artifact_path}. {hint}")

        print("Loading SQLite database & AI models (Scikit-learn TF-IDF, SVD, TensorFlow NCF)...")
        db = BookDatabase()
        books_df = db.get_all_books_df()
        cb_model = ContentBasedRecommender.load(MODELS_DIR / "content_based.joblib")
        svd_model = SVDCollaborativeRecommender.load(MODELS_DIR / "collaborative_svd.joblib")
        tf_model = NeuralCollaborativeRecommender.load(MODELS_DIR)

        db_ids = books_df["book_id"].astype(int).values
        if not np.array_equal(db_ids, cb_model.book_ids):
            raise RuntimeError(
                "SQLite catalog book IDs do not match content_based.joblib. "
                "Re-run: python src/enrich_modern_books.py"
            )

        engine = HybridBookRecommender(books_df, cb_model, svd_model, tf_model)
        _state["db"] = db
        _state["engine"] = engine
        print(f"AI recommendation engine ready ({len(db_ids):,} books verified).")
    return _state["db"], _state["engine"]


def _clean_record(rec: dict) -> dict:
    """Convert numpy/NaN values into JSON-safe native Python types."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = None if (np.isnan(v) or np.isinf(v)) else float(v)
        elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            out[k] = None
        else:
            out[k] = v
    return out


def _read_json(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


async def _parse_json_body(request: Request) -> tuple[Optional[dict], Optional[JSONResponse]]:
    try:
        body = await request.json()
    except Exception:
        return None, JSONResponse({"error": "Invalid JSON request body."}, status_code=400)
    if not isinstance(body, dict):
        return None, JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
    return body, None


def _parse_bounded_int(raw: Any, default: int, lo: int, hi: int, name: str) -> tuple[Optional[int], Optional[JSONResponse]]:
    if raw is None or raw == "":
        return default, None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None, JSONResponse({"error": f"Parameter '{name}' must be an integer."}, status_code=400)
    return max(lo, min(hi, val)), None


def _user_payload(db: BookDatabase, engine: HybridBookRecommender, user: dict) -> dict:
    uid = int(user["user_id"])
    ratings_dict = db.get_user_ratings_dict(uid)
    n_ratings = len(ratings_dict)
    n_cf_ratings = engine.count_supported_cf_ratings(ratings_dict)
    reading_ids = sorted(db.get_reading_list_ids(uid))
    w_cb, w_tf, w_svd, mode_label, stage_key = HybridBookRecommender.get_dynamic_weights(n_ratings, n_cf_ratings)
    return {
        **user,
        "is_demo": user["username"] in DEMO_USERNAMES,
        "ratings_count": n_ratings,
        "cf_ratings_count": n_cf_ratings,
        "ratings_map": {str(k): v for k, v in ratings_dict.items()},
        "reading_list_ids": reading_ids,
        "ai_mode": {
            "label": mode_label,
            "stage": stage_key,
            "weights": {"content": w_cb, "tf_ncf": w_tf, "svd": w_svd},
        },
    }


def _require_owner(request: Request, target_uid: int) -> Optional[JSONResponse]:
    """Verify the signed session cookie belongs to target_uid."""
    session_uid = request.session.get("user_id")
    if session_uid is None:
        return JSONResponse({"error": "Authentication required. Please sign in."}, status_code=401)
    if int(session_uid) != int(target_uid):
        return JSONResponse({"error": "Access denied. You can only access your own reader profile."}, status_code=403)
    return None


def _resolve_session_uid(request: Request, requested_uid_raw: Optional[str]) -> tuple[Optional[int], Optional[JSONResponse]]:
    """Resolve active user ID strictly from signed session; reject cross-user requests."""
    session_uid = request.session.get("user_id")
    if session_uid is None:
        return None, JSONResponse({"error": "Authentication required. Please sign in."}, status_code=401)
    session_uid = int(session_uid)
    if requested_uid_raw is not None and requested_uid_raw != "":
        try:
            req_uid = int(requested_uid_raw)
        except ValueError:
            return None, JSONResponse({"error": "Invalid user_id parameter."}, status_code=400)
        if req_uid != session_uid:
            return None, JSONResponse({"error": "Access denied. Cannot view another reader's profile."}, status_code=403)
    return session_uid, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
async def index_page(request: Request):
    return FileResponse(WEB_DIR / "index.html")


def api_bootstrap(request: Request):
    db, engine = get_engine()
    demo_users = []
    if DEMO_MODE:
        for du in db.list_demo_users():
            r_dict = db.get_user_ratings_dict(du["user_id"])
            n_r = len(r_dict)
            n_cf = engine.count_supported_cf_ratings(r_dict)
            if n_r == 0:
                stage_txt = "Cold start"
            elif n_cf < 5:
                stage_txt = f"Warm-up ({n_r})"
            else:
                stage_txt = f"{n_r} ratings"
            demo_users.append({
                "user_id": du["user_id"],
                "username": du["username"],
                "display_name": du["display_name"],
                "favorite_genres": du["favorite_genres"],
                "ratings_count": n_r,
                "stage": stage_txt,
            })

    stats = _read_json(REPORTS_DIR / "dataset_stats.json")
    return JSONResponse({
        "demo_mode": DEMO_MODE,
        "genres": ALL_GENRES,
        "demo_users": demo_users,
        "dataset_stats": stats,
    })


def api_me(request: Request):
    """Return the authenticated session reader (or auto-start default demo session on first visit)."""
    db, engine = get_engine()
    session_uid = request.session.get("user_id")

    if session_uid is None:
        if DEMO_MODE and not request.session.get("logged_out"):
            default_demo = db.get_user_by_username("demo_nonfiction")
            if default_demo:
                request.session["user_id"] = int(default_demo["user_id"])
                return JSONResponse({"authenticated": True, "user": _user_payload(db, engine, default_demo)})
        return JSONResponse({"authenticated": False, "user": None})

    user = db.get_user_by_id(int(session_uid))
    if not user:
        request.session.clear()
        return JSONResponse({"authenticated": False, "user": None})
    return JSONResponse({"authenticated": True, "user": _user_payload(db, engine, user)})


async def api_demo_switch(request: Request):
    """Switch active signed session strictly to one of the 4 seeded demo accounts."""
    if not DEMO_MODE:
        return JSONResponse({"error": "Demo profile switching is disabled."}, status_code=403)
    body, err = await _parse_json_body(request)
    if err:
        return err
    username = str(body.get("username", "")).strip().lower()
    if username not in DEMO_USERNAMES:
        return JSONResponse({"error": "Only explicitly seeded demo profiles may be selected here."}, status_code=403)

    db, engine = get_engine()
    user = await run_in_threadpool(db.get_user_by_username, username)
    if not user:
        return JSONResponse({"error": "Demo reader not found."}, status_code=404)

    request.session.pop("logged_out", None)
    request.session["user_id"] = int(user["user_id"])
    payload = await run_in_threadpool(_user_payload, db, engine, user)
    return JSONResponse({"user": payload})


async def api_login(request: Request):
    body, err = await _parse_json_body(request)
    if err:
        return err
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    if not username or not password:
        return JSONResponse({"error": "Username and password are required."}, status_code=400)

    db, engine = get_engine()
    user = await run_in_threadpool(db.authenticate_user, username, password)
    if not user:
        return JSONResponse({"error": "Invalid username or password."}, status_code=401)

    request.session.pop("logged_out", None)
    request.session["user_id"] = int(user["user_id"])
    payload = await run_in_threadpool(_user_payload, db, engine, user)
    return JSONResponse({"user": payload})


async def api_register(request: Request):
    body, err = await _parse_json_body(request)
    if err:
        return err
    username = str(body.get("username", "")).strip()
    display_name = str(body.get("display_name", "")).strip()
    password = str(body.get("password", ""))
    raw_genres = body.get("favorite_genres", [])
    if not isinstance(raw_genres, list):
        return JSONResponse({"error": "favorite_genres must be a list of valid genre names."}, status_code=400)
    favorite_genres = [g for g in raw_genres if isinstance(g, str) and g in ALL_GENRES]

    db, engine = get_engine()
    ok, msg, created = await run_in_threadpool(db.register_user, username, display_name, password, favorite_genres)
    if not ok or not created:
        return JSONResponse({"error": msg}, status_code=400)

    request.session.pop("logged_out", None)
    request.session["user_id"] = int(created["user_id"])
    payload = await run_in_threadpool(_user_payload, db, engine, created)
    return JSONResponse({"message": msg, "user": payload}, status_code=201)


async def api_logout(request: Request):
    request.session.clear()
    request.session["logged_out"] = True
    return JSONResponse({"message": "Signed out."})


def api_get_user(request: Request):
    uid = int(request.path_params["user_id"])
    auth_err = _require_owner(request, uid)
    if auth_err:
        return auth_err

    db, engine = get_engine()
    user = db.get_user_by_id(uid)
    if not user:
        return JSONResponse({"error": "Reader profile not found."}, status_code=404)

    hist_df = db.get_user_ratings_df(uid)
    rl_df = db.get_reading_list_df(uid)
    genre_counts = hist_df["primary_genre"].value_counts().to_dict() if not hist_df.empty else {}
    return JSONResponse({
        "user": _user_payload(db, engine, user),
        "ratings_history": [_clean_record(r) for r in hist_df.to_dict(orient="records")],
        "reading_list": [_clean_record(r) for r in rl_df.to_dict(orient="records")],
        "genre_breakdown": [{"genre": k, "count": int(v)} for k, v in genre_counts.items()],
    })


async def api_update_genres(request: Request):
    uid = int(request.path_params["user_id"])
    auth_err = _require_owner(request, uid)
    if auth_err:
        return auth_err
    body, err = await _parse_json_body(request)
    if err:
        return err
    raw_genres = body.get("favorite_genres", [])
    if not isinstance(raw_genres, list):
        return JSONResponse({"error": "favorite_genres must be a list."}, status_code=400)
    genres = [g for g in raw_genres if isinstance(g, str) and g in ALL_GENRES]

    db, engine = get_engine()
    await run_in_threadpool(db.update_favorite_genres, uid, genres)
    user = await run_in_threadpool(db.get_user_by_id, uid)
    if not user:
        return JSONResponse({"error": "Reader profile not found."}, status_code=404)
    payload = await run_in_threadpool(_user_payload, db, engine, user)
    return JSONResponse({"message": "Genre preferences saved", "user": payload})


async def api_upsert_rating(request: Request):
    uid = int(request.path_params["user_id"])
    auth_err = _require_owner(request, uid)
    if auth_err:
        return auth_err
    body, err = await _parse_json_body(request)
    if err:
        return err

    raw_book_id = body.get("book_id")
    raw_rating = body.get("rating")
    if isinstance(raw_book_id, bool) or isinstance(raw_rating, bool):
        return JSONResponse({"error": "book_id and rating must be integers."}, status_code=400)
    try:
        book_id = int(raw_book_id)
        rating_f = float(raw_rating)
    except (TypeError, ValueError):
        return JSONResponse({"error": "Valid integer book_id and rating (1-5) are required."}, status_code=400)

    if not math.isfinite(rating_f) or rating_f != int(rating_f) or int(rating_f) < 1 or int(rating_f) > 5:
        return JSONResponse({"error": "Rating must be a whole number from 1 to 5."}, status_code=400)

    db, engine = get_engine()
    book = await run_in_threadpool(db.get_book_by_id, book_id)
    if not book:
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)

    try:
        await run_in_threadpool(db.add_or_update_rating, uid, book_id, float(int(rating_f)))
    except sqlite3.Error as exc:
        logger.warning("SQLite error updating rating for user %s: %s", uid, exc)
        return JSONResponse({"error": "Could not save rating."}, status_code=400)

    user = await run_in_threadpool(db.get_user_by_id, uid)
    payload = await run_in_threadpool(_user_payload, db, engine, user)
    return JSONResponse({"message": "Rating saved", "user": payload})


def api_delete_rating(request: Request):
    uid = int(request.path_params["user_id"])
    auth_err = _require_owner(request, uid)
    if auth_err:
        return auth_err
    book_id = int(request.path_params["book_id"])

    db, engine = get_engine()
    db.delete_rating(uid, book_id)
    user = db.get_user_by_id(uid)
    return JSONResponse({"message": "Rating removed", "user": _user_payload(db, engine, user)})


def api_toggle_reading_list(request: Request):
    uid = int(request.path_params["user_id"])
    auth_err = _require_owner(request, uid)
    if auth_err:
        return auth_err
    book_id = int(request.path_params["book_id"])

    db, engine = get_engine()
    if not db.get_book_by_id(book_id):
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)

    try:
        saved = db.toggle_reading_list(uid, book_id)
    except sqlite3.Error as exc:
        logger.warning("SQLite error toggling shelf for user %s: %s", uid, exc)
        return JSONResponse({"error": "Could not update reading list."}, status_code=400)

    user = db.get_user_by_id(uid)
    return JSONResponse({
        "saved": saved,
        "message": "Saved to shelf" if saved else "Removed from shelf",
        "user": _user_payload(db, engine, user),
    })


def api_recommendations(request: Request):
    uid, auth_err = _resolve_session_uid(request, request.query_params.get("user_id"))
    if auth_err:
        return auth_err

    algorithm = request.query_params.get("algorithm", "hybrid").strip().lower()
    if algorithm not in ALLOWED_ALGORITHMS:
        return JSONResponse({"error": f"Unsupported algorithm '{algorithm}'."}, status_code=400)

    genre = request.query_params.get("genre", "All Genres")
    if genre != "All Genres" and genre not in ALL_GENRES:
        return JSONResponse({"error": f"Unknown genre '{genre}'."}, status_code=400)

    limit, lim_err = _parse_bounded_int(request.query_params.get("limit"), 16, 1, 24, "limit")
    if lim_err:
        return lim_err

    db, engine = get_engine()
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
        "user": _user_payload(db, engine, user),
        "books": books,
    })


def api_search_books(request: Request):
    db, _ = get_engine()
    q = request.query_params.get("q", "")[:120]
    genre = request.query_params.get("genre", "All Genres")
    if genre != "All Genres" and genre not in ALL_GENRES:
        return JSONResponse({"error": f"Unknown genre '{genre}'."}, status_code=400)

    sort = request.query_params.get("sort", "popular").strip().lower()
    if sort not in ALLOWED_SORTS:
        return JSONResponse({"error": f"Unsupported sort '{sort}'."}, status_code=400)

    limit, lim_err = _parse_bounded_int(request.query_params.get("limit"), 25, 1, 48, "limit")
    if lim_err:
        return lim_err
    offset, off_err = _parse_bounded_int(request.query_params.get("offset"), 0, 0, 5000, "offset")
    if off_err:
        return off_err

    df, has_more, total_matches = db.search_books(query=q, genre=genre, sort=sort, limit=limit, offset=offset)
    books = [_clean_record(r) for r in df.to_dict(orient="records")] if not df.empty else []
    return JSONResponse({
        "books": books,
        "page_count": len(books),
        "total_matches": total_matches,
        "has_more": has_more,
        "offset": offset,
    })


def api_book_detail(request: Request):
    db, _ = get_engine()
    book_id = int(request.path_params["book_id"])
    book = db.get_book_by_id(book_id)
    if not book:
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)
    return JSONResponse({"book": _clean_record(book)})


def api_similar_books(request: Request):
    _, engine = get_engine()
    book_id = int(request.path_params["book_id"])
    limit, lim_err = _parse_bounded_int(request.query_params.get("limit"), 10, 1, 20, "limit")
    if lim_err:
        return lim_err
    seed = engine.book_lookup.get(book_id)
    if not seed:
        return JSONResponse({"error": "Book not found in catalog."}, status_code=404)
    sim_df = engine.recommend_similar_books(book_id, top_n=limit)
    similar = [_clean_record(r) for r in sim_df.to_dict(orient="records")] if not sim_df.empty else []
    seed_out = _clean_record({**seed, "book_id": book_id})
    return JSONResponse({"seed": seed_out, "books": similar})


def api_explore(request: Request):
    uid, auth_err = _resolve_session_uid(request, request.query_params.get("user_id"))
    if auth_err:
        return auth_err
    limit, lim_err = _parse_bounded_int(request.query_params.get("limit"), 10, 1, 20, "limit")
    if lim_err:
        return lim_err

    db, engine = get_engine()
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


def api_evaluation(request: Request):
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
            "caption": f"Distribution of {n_cf:,} active-user ratings (1 to 5 stars) alongside the 12 most frequent genres across the {n_base:,} Goodbooks-10k base books (enriched to {n_total:,} titles with contemporary bestsellers).",
        },
        {
            "file": "02_tf_training_curve.png",
            "url": "/figures/02_tf_training_curve.png",
            "title": "TensorFlow Neural Collaborative Filtering learning curve",
            "caption": f"Validation RMSE reached its optimum of {best_val_rmse:.4f} at Epoch {best_ep} (strict 90/10 split before mean-centering); EarlyStopping halted training and restored the optimal weights.",
        },
        {
            "file": "03_accuracy_comparison.png",
            "url": "/figures/03_accuracy_comparison.png",
            "title": "Rating prediction error: RMSE and MAE across estimators",
            "caption": f"Evaluated on {n_test:,} held-out test ratings with train-only priors. The Hybrid AI System achieves the lowest RMSE ({hyb.get('rmse', 0):.4f}) and MAE ({hyb.get('mae', 0):.4f}), reducing RMSE by {rmse_drop:.1f}% over the item baseline.",
        },
        {
            "file": "04_ranking_metrics_comparison.png",
            "url": "/figures/04_ranking_metrics_comparison.png",
            "title": "Full-pool Top-10 ranking quality (all 1,385 CF books)",
            "caption": f"Evaluated across 400 sampled test readers over all unseen CF books (relevant threshold 4+ stars). Hybrid achieves NDCG@10 of {hyb.get('ndcg_at_10', 0):.4f} and Recall@10 of {hyb.get('recall_at_10', 0):.4f}.",
        },
        {
            "file": "05_coverage_and_diversity.png",
            "url": "/figures/05_coverage_and_diversity.png",
            "title": "Beyond accuracy: catalog coverage and per-list genre spread",
            "caption": f"Compares distinct catalog reach (%) and average unique primary genres per Top-10 list across all five models on the full CF pool.",
        },
        {
            "file": "06_topk_sensitivity.png",
            "url": "/figures/06_topk_sensitivity.png",
            "title": "Unified Top-K sensitivity (K = 3, 5, 10, 20 — full CF pool)",
            "caption": "Derived from a single ranking per reader comparing Precision@K, Recall@K, NDCG@K, catalog coverage, and per-list genre spread across K = 3, 5, 10, and 20.",
        },
        {
            "file": "07_api_latency_benchmark.png",
            "url": "/figures/07_api_latency_benchmark.png",
            "title": "Single-client local HTTP loopback response time (ms)",
            "caption": "Measured via real HTTP requests (100 serial warm GETs per endpoint against local Uvicorn on 127.0.0.1). Does not include cold startup, TLS, concurrent load, or external cover fetches.",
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
    Route("/api/me", api_me),
    Route("/api/demo/switch", api_demo_switch, methods=["POST"]),
    Route("/api/auth/login", api_login, methods=["POST"]),
    Route("/api/auth/register", api_register, methods=["POST"]),
    Route("/api/auth/logout", api_logout, methods=["POST"]),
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


middleware = [
    Middleware(
        SessionMiddleware,
        secret_key=_load_or_create_session_secret(),
        session_cookie="folio_session",
        same_site="lax",
        https_only=os.environ.get("FOLIO_HTTPS_ONLY", "0") == "1",
        max_age=60 * 60 * 24 * 7,
    )
]

app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)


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
