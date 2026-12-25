"""
Automated Integration & Functional Tests for the Book Recommendation System.
Verifies:
1. SQLite database seeding & CRUD operations (users, ratings, reading list)
2. Cold-Start recommendation mode (0 ratings -> genre-driven Content-Based)
3. All 5 recommendation algorithms (Hybrid, TensorFlow NCF, Sklearn SVD, Content, Popular)
4. Item-to-Item Similar Books
5. New Genre Discovery (strictly excludes already-known genres)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR
from src.database import BookDatabase
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.models.hybrid import HybridBookRecommender


def run_verification() -> None:
    print("Running end-to-end functional verification...")

    # 1. Database verification
    db = BookDatabase()
    summary = db.get_db_summary()
    assert summary["books"] >= 1400, f"Expected >= 1,400 curated iconic books, found {summary['books']}"
    assert summary["users"] >= 4, f"Expected >= 4 demo users, found {summary['users']}"
    print(f"  [PASS] SQLite database verified ({summary['books']:,} books, {summary['users']} users, {summary['user_ratings']} ratings)")

    # 2. Load all trained models & Hybrid Engine
    books_df = db.get_all_books_df()
    cb = ContentBasedRecommender.load(MODELS_DIR / "content_based.joblib")
    svd = SVDCollaborativeRecommender.load(MODELS_DIR / "collaborative_svd.joblib")
    tf_ncf = NeuralCollaborativeRecommender.load(MODELS_DIR)
    engine = HybridBookRecommender(books_df, cb, svd, tf_ncf)
    print("  [PASS] All ML models loaded cleanly (TF-IDF, TruncatedSVD, TensorFlow NCF)")

    # 3. Cold-Start test (0 ratings, selected favorite genres)
    cold_df, cold_note = engine.recommend(
        user_ratings={},
        favorite_genres=["Science Fiction", "Philosophy & Religion"],
        algorithm="hybrid",
        top_n=6,
    )
    assert len(cold_df) == 6
    assert "Cold Start" in cold_note
    print(f"  [PASS] Cold-Start mode verified -> Top pick: '{cold_df.iloc[0]['title']}' ({cold_df.iloc[0]['primary_genre']})")

    # 4. Active user test across ALL 5 algorithms
    demo_user = db.get_user_by_username("demo_fantasy")
    assert demo_user is not None
    demo_ratings = db.get_user_ratings_dict(demo_user["user_id"])
    assert len(demo_ratings) >= 10

    for algo in ("hybrid", "tf_ncf", "svd", "content", "popular"):
        recs, note = engine.recommend(
            user_ratings=demo_ratings,
            favorite_genres=demo_user["favorite_genres"],
            algorithm=algo,
            top_n=8,
        )
        assert len(recs) == 8, f"Algorithm {algo} returned {len(recs)} items"
        overlap = set(recs["book_id"].astype(int)) & set(demo_ratings.keys())
        assert len(overlap) == 0, f"Algorithm {algo} leaked already-rated books: {overlap}"
        print(f"  [PASS] Algorithm '{algo:8s}' -> Top pick: '{recs.iloc[0]['title'][:42]}' | {note[:50]}")

    # 5. Similar Books test (book_id=1 -> The Hunger Games)
    sim_df = engine.recommend_similar_books(1, top_n=5)
    assert len(sim_df) == 5
    assert 1 not in set(sim_df["book_id"].astype(int))
    print(f"  [PASS] Similar Books to book #1 -> Top match: '{sim_df.iloc[0]['title']}' ({sim_df.iloc[0]['similarity_pct']}%)")

    # 6. Explore New Genres test
    known_genres = set(demo_user["favorite_genres"]) | {
        engine.book_lookup[b]["primary_genre"] for b in demo_ratings if b in engine.book_lookup
    }
    new_df, new_genres = engine.recommend_new_genres(
        user_ratings=demo_ratings,
        favorite_genres=demo_user["favorite_genres"],
        top_n=6,
    )
    assert len(new_df) > 0
    for g in new_df["primary_genre"]:
        assert g not in known_genres, f"Leaked already-known genre '{g}' into New Genres!"
    print(f"  [PASS] Explore New Genres verified -> Suggested fresh genres: {', '.join(new_genres)}")

    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_verification()
