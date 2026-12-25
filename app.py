"""
AI-Based Personalized Book Recommendation System — Lightweight Web Interface (Streamlit)
Thesis Project by Yousef Elfadaly (ID: 105838) | Advisor: dr Serhii Lupenko

Features:
1. User Accounts & Cold-Start Genre Onboarding (stored dynamically in SQLite)
2. Personalized Recommendations (Hybrid AI, TensorFlow NCF, Sklearn SVD, Content-Based, Popularity)
3. Real-Time Dynamic Learning (rate any book -> saved to SQLite -> recommendations update immediately)
4. Similar Books Discovery (Item-to-Item TF-IDF + Neural Embeddings)
5. Explore New Genres (Cross-Genre Discovery beyond the filter bubble)
6. Model Evaluation & Thesis Analytics Dashboard (RMSE, MAE, Precision@10, Recall@10, NDCG@10, Charts)
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.config import ALL_GENRES, FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.database import BookDatabase
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.models.hybrid import HybridBookRecommender

# ---------------------------------------------------------------------------
# Page Configuration & Custom Editorial Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Book Recommendation System — Thesis Demo",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.book-card {
    background: #FFFFFF;
    border: 1px solid #E2DDD2;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 14px;
    box-shadow: 0 2px 6px rgba(30, 58, 95, 0.06);
}
.book-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #1E3A5F;
    margin-bottom: 2px;
    line-height: 1.3;
}
.book-author {
    font-size: 0.86rem;
    color: #475569;
    margin-bottom: 6px;
}
.genre-pill {
    display: inline-block;
    background: #EEF2F7;
    color: #1E3A5F;
    border: 1px solid #CBD5E1;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.74rem;
    font-weight: 600;
    margin-right: 4px;
    margin-bottom: 4px;
}
.score-pill {
    display: inline-block;
    background: #FEF6E0;
    color: #8A6914;
    border: 1px solid #E8CE82;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.74rem;
    font-weight: 700;
}
.reason-text {
    font-size: 0.80rem;
    color: #334155;
    background: #FAF8F4;
    border-left: 3px solid #C59B27;
    padding: 6px 8px;
    border-radius: 4px;
    margin-top: 8px;
    margin-bottom: 8px;
}
.mode-banner {
    background: linear-gradient(90deg, #1E3A5F 0%, #2B507E 100%);
    color: #FFFFFF;
    padding: 12px 18px;
    border-radius: 10px;
    margin-bottom: 16px;
    font-size: 0.92rem;
}
.mode-banner strong {
    color: #F4D57B;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FALLBACK_COVER = "https://s.gr-assets.com/assets/nophoto/book/111x148-bcc042a9c91a29c1d680899eff700a03.png"


# ---------------------------------------------------------------------------
# Cached Resource Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading AI recommendation models (Scikit-learn & TensorFlow)...")
def load_engine() -> tuple[BookDatabase, HybridBookRecommender]:
    db = BookDatabase()
    books_df = db.get_all_books_df()
    cb_model = ContentBasedRecommender.load(MODELS_DIR / "content_based.joblib")
    svd_model = SVDCollaborativeRecommender.load(MODELS_DIR / "collaborative_svd.joblib")
    tf_model = NeuralCollaborativeRecommender.load(MODELS_DIR)
    engine = HybridBookRecommender(books_df, cb_model, svd_model, tf_model)
    return db, engine


def load_json_safe(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Reusable Book Card Renderer
# ---------------------------------------------------------------------------
def render_book_card(
    book: dict,
    db: BookDatabase,
    user_id: int,
    user_ratings: dict[int, float],
    reading_list_ids: set[int],
    key_prefix: str,
    score_label: str = "",
    reason: str = "",
) -> None:
    bid = int(book["book_id"])
    cover = book.get("image_url") or FALLBACK_COVER
    title = str(book.get("title", "Unknown"))
    authors = str(book.get("authors", "Unknown"))
    year = int(book.get("original_publication_year", 2000))
    avg_r = float(book.get("average_rating", 4.0))
    primary_genre = str(book.get("primary_genre", "Fiction"))

    with st.container(border=True):
        c_img, c_info = st.columns([1, 2.3], gap="small")
        with c_img:
            st.image(cover, width=96)
        with c_info:
            short_title = title if len(title) <= 58 else title[:55] + "..."
            short_author = authors if len(authors) <= 38 else authors[:35] + "..."
            st.markdown(f"<div class='book-title'>{short_title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='book-author'>{short_author} ({year})</div>", unsafe_allow_html=True)
            badges = f"<span class='genre-pill'>{primary_genre}</span><span class='score-pill'>★ {avg_r:.2f}</span>"
            if score_label:
                badges += f" <span class='score-pill'>{score_label}</span>"
            st.markdown(badges, unsafe_allow_html=True)

        if reason:
            st.markdown(f"<div class='reason-text'>{reason}</div>", unsafe_allow_html=True)

        # Interactive Rating + Save to Reading List controls
        current_rating = user_ratings.get(bid)
        r_col, b_col, s_col = st.columns([2.2, 1.3, 1.3], gap="small")
        with r_col:
            default_idx = int(current_rating) - 1 if current_rating in (1, 2, 3, 4, 5) else 4
            chosen_star = st.selectbox(
                "Rate",
                options=[1, 2, 3, 4, 5],
                index=default_idx,
                format_func=lambda x: f"{'★' * x} ({x})",
                key=f"{key_prefix}_sel_{bid}",
                label_visibility="collapsed",
            )
        with b_col:
            btn_label = "Update" if current_rating is not None else "Rate"
            if st.button(btn_label, key=f"{key_prefix}_rate_{bid}", width="stretch"):
                db.add_or_update_rating(user_id, bid, float(chosen_star))
                st.toast(f"Saved {chosen_star}★ rating for '{short_title}'! Updating AI recommendations...")
                st.rerun()
        with s_col:
            in_list = bid in reading_list_ids
            save_label = "Saved ✓" if in_list else "+ List"
            if st.button(save_label, key=f"{key_prefix}_save_{bid}", width="stretch"):
                added = db.toggle_reading_list(user_id, bid)
                st.toast("Added to Reading List" if added else "Removed from Reading List")
                st.rerun()


# ---------------------------------------------------------------------------
# Authentication / Cold-Start Onboarding Sidebar
# ---------------------------------------------------------------------------
def render_auth_sidebar(db: BookDatabase) -> dict | None:
    st.sidebar.markdown("## 📚 BookAI Recommender")
    st.sidebar.caption("Thesis Prototype • Yousef Elfadaly (105838)")
    st.sidebar.divider()

    if "user_id" not in st.session_state:
        st.session_state.user_id = None

    # Active logged-in state
    if st.session_state.user_id is not None:
        user = db.get_user_by_id(st.session_state.user_id)
        if user is None:
            st.session_state.user_id = None
            st.rerun()

        ratings_dict = db.get_user_ratings_dict(user["user_id"])
        saved_ids = db.get_reading_list_ids(user["user_id"])
        _, _, _, mode_label = HybridBookRecommender.get_dynamic_weights(len(ratings_dict))

        st.sidebar.success(f"Signed in as **{user['display_name']}**")
        m1, m2 = st.sidebar.columns(2)
        m1.metric("Rated Books", len(ratings_dict))
        m2.metric("Reading List", len(saved_ids))
        st.sidebar.info(f"**Active AI Mode:**\n\n{mode_label}")

        if user["favorite_genres"]:
            st.sidebar.caption("**Selected Genres:** " + ", ".join(user["favorite_genres"]))

        st.sidebar.divider()
        st.sidebar.markdown("##### Quick Demo Switcher")
        demo_users = db.list_demo_users()
        for du in demo_users:
            if du["user_id"] != user["user_id"]:
                if st.sidebar.button(f"Switch → {du['display_name'].split('(')[0].strip()}", key=f"sw_{du['user_id']}", width="stretch"):
                    st.session_state.user_id = du["user_id"]
                    st.rerun()

        st.sidebar.divider()
        if st.sidebar.button("Log Out", width="stretch"):
            st.session_state.user_id = None
            st.rerun()
        return user

    # Not logged in: Quick Demo + Login + Register tabs
    auth_mode = st.sidebar.radio(
        "Access System",
        ["Quick Demo Personas", "Sign In", "New User (Cold Start)"],
        label_visibility="collapsed",
    )

    if auth_mode == "Quick Demo Personas":
        st.sidebar.caption("Pick a preset reader to test Cold-Start vs. Active Collaborative Filtering instantly:")
        demo_users = db.list_demo_users()
        for du in demo_users:
            n_r = len(db.get_user_ratings_dict(du["user_id"]))
            badge = "0 ratings • Cold Start" if n_r == 0 else f"{n_r} ratings • Full Hybrid"
            if st.sidebar.button(f"{du['display_name']}\n({badge})", key=f"demo_login_{du['user_id']}", width="stretch"):
                st.session_state.user_id = du["user_id"]
                st.rerun()

    elif auth_mode == "Sign In":
        with st.sidebar.form("login_form"):
            username = st.text_input("Username", placeholder="e.g. demo_fantasy")
            password = st.text_input("Password", type="password", placeholder="demo123 for demo accounts")
            submitted = st.form_submit_button("Sign In", width="stretch")
            if submitted:
                user = db.authenticate_user(username, password)
                if user:
                    st.session_state.user_id = user["user_id"]
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

    else:
        st.sidebar.caption("Create a brand-new account and pick favorite genres to test our **Cold-Start Solution**:")
        with st.sidebar.form("register_form"):
            new_user = st.text_input("Username", placeholder="e.g. ahmed_reads")
            new_name = st.text_input("Display Name", placeholder="Ahmed")
            new_pass = st.text_input("Password", type="password")
            fav_genres = st.multiselect("Pick 2–4 Favorite Genres (Cold-Start Onboarding)", ALL_GENRES, default=["Fantasy", "Science Fiction"])
            reg_btn = st.form_submit_button("Create Account & Start", width="stretch")
            if reg_btn:
                ok, msg, created = db.register_user(new_user, new_name, new_pass, fav_genres)
                if ok and created:
                    st.session_state.user_id = created["user_id"]
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    return None


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    # Verify trained models exist
    required_files = [
        MODELS_DIR / "content_based.joblib",
        MODELS_DIR / "collaborative_svd.joblib",
        MODELS_DIR / "ncf_model.keras",
    ]
    if not all(p.exists() for p in required_files):
        st.error("Trained ML models were not found. Please run `python run_pipeline.py` first.")
        st.stop()

    db, engine = load_engine()
    user = render_auth_sidebar(db)

    # Top Header
    st.title("AI-Based Personalized Book Recommendation System")
    st.caption(
        "Hybrid Machine Learning Engine combining **Content-Based Filtering (Scikit-learn TF-IDF)**, "
        "**Collaborative Filtering (Scikit-learn SVD)**, and **Neural Collaborative Filtering (TensorFlow/Keras)**."
    )

    if user is None:
        st.info("👈 **Choose a Demo Persona** or **Create a New Account** in the left sidebar to explore personalized book recommendations!")
        # Still show the Thesis Evaluation preview to visitors
        stats = load_json_safe(REPORTS_DIR / "dataset_stats.json")
        if stats:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Books in Catalog", f"{stats.get('catalog_books_count', 10000):,}")
            c2.metric("Ratings Analyzed", f"{stats.get('cf_ratings_count', 0):,}")
            c3.metric("Active Readers", f"{stats.get('cf_users_count', 0):,}")
            c4.metric("ML Models Compared", "5 Approaches")
        if (FIGURES_DIR / "03_accuracy_comparison.png").exists():
            st.image(str(FIGURES_DIR / "03_accuracy_comparison.png"), caption="Model Accuracy Comparison (RMSE & MAE on Held-Out Test Set)")
        return

    user_id = user["user_id"]
    user_ratings = db.get_user_ratings_dict(user_id)
    reading_list_ids = db.get_reading_list_ids(user_id)
    favorite_genres = user["favorite_genres"]

    tab_rec, tab_search, tab_similar, tab_explore, tab_profile, tab_eval = st.tabs(
        [
            "🎯 For You",
            "🔍 Browse & Rate",
            "📖 Similar Books",
            "🧭 Explore New Genres",
            "👤 My Profile",
            "📊 Evaluation & Thesis Charts",
        ]
    )

    # =======================================================================
    # TAB 1: Personalized Recommendations
    # =======================================================================
    with tab_rec:
        ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.5, 1.0])
        algo_options = {
            "Hybrid AI System (Recommended)": "hybrid",
            "Neural Collaborative Filtering (TensorFlow)": "tf_ncf",
            "Collaborative Filtering (Scikit-learn SVD)": "svd",
            "Content-Based Filtering (Scikit-learn TF-IDF)": "content",
            "Popularity Baseline": "popular",
        }
        with ctrl1:
            chosen_algo_label = st.selectbox("Recommendation Algorithm", list(algo_options.keys()))
            algo_key = algo_options[chosen_algo_label]
        with ctrl2:
            genre_filter = st.selectbox("Filter by Genre", ["All Genres"] + ALL_GENRES)
        with ctrl3:
            top_n = st.selectbox("Results", [6, 9, 12], index=1)

        recs_df, strategy_note = engine.recommend(
            user_ratings=user_ratings,
            favorite_genres=favorite_genres,
            algorithm=algo_key,
            top_n=top_n,
            genre_filter=genre_filter,
        )

        st.markdown(
            f"<div class='mode-banner'><strong>Active Strategy:</strong> {strategy_note}</div>",
            unsafe_allow_html=True,
        )

        if len(user_ratings) == 0:
            st.info(
                "**Cold Start Solution Active:** You haven't rated any books yet, so the system uses your selected "
                f"favorite genres (**{', '.join(favorite_genres) if favorite_genres else 'Popular Classics'}**) with "
                "Content-Based TF-IDF + Bayesian Quality. Rate 1–5 books below to watch TensorFlow NCF & SVD activate automatically!"
            )

        if recs_df.empty:
            st.warning("No matching books found for this filter. Try selecting 'All Genres'.")
        else:
            cols = st.columns(3)
            for i, row in enumerate(recs_df.to_dict(orient="records")):
                with cols[i % 3]:
                    score_txt = (
                        f"Pred {row['predicted_rating']:.1f}★"
                        if algo_key in ("tf_ncf", "svd") and len(user_ratings) > 0
                        else f"Match {row['match_score']:.0f}%"
                    )
                    render_book_card(
                        row, db, user_id, user_ratings, reading_list_ids,
                        key_prefix=f"rec_{algo_key}",
                        score_label=score_txt,
                        reason=row.get("reason", ""),
                    )

    # =======================================================================
    # TAB 2: Browse & Rate Catalog (All 10,000 Books)
    # =======================================================================
    with tab_search:
        st.subheader("Search 10,000 Books & Rate to Teach the AI")
        s1, s2 = st.columns([2.5, 1.5])
        with s1:
            query = st.text_input("Search by title, author, or topic tag", placeholder="e.g. Harry Potter, Dune, Agatha Christie, psychology...")
        with s2:
            browse_genre = st.selectbox("Category", ["All Genres"] + ALL_GENRES, key="browse_genre")

        results_df = db.search_books(query=query, genre=browse_genre, limit=18)
        st.caption(f"Showing top {len(results_df)} matching books sorted by reader popularity.")
        cols = st.columns(3)
        for i, row in enumerate(results_df.to_dict(orient="records")):
            with cols[i % 3]:
                my_r = user_ratings.get(int(row["book_id"]))
                lbl = f"Your Rating: {int(my_r)}★" if my_r else ""
                render_book_card(
                    row, db, user_id, user_ratings, reading_list_ids,
                    key_prefix="browse",
                    score_label=lbl,
                )

    # =======================================================================
    # TAB 3: Item-to-Item Similar Books
    # =======================================================================
    with tab_similar:
        st.subheader("Find Similar Books (Item-to-Item AI Similarity)")
        st.caption("Combines Scikit-learn TF-IDF content similarity with learned TensorFlow neural book embeddings.")

        sim_query = st.text_input("Type a book title or author to pick a seed book", value="The Hunger Games", key="sim_search")
        matches_df = db.search_books(query=sim_query, limit=25)
        if matches_df.empty:
            st.warning("No books matched your search. Try another title.")
        else:
            options = {
                f"{r.title} — {r.authors} ({r.original_publication_year})": int(r.book_id)
                for r in matches_df.itertuples(index=False)
            }
            selected_label = st.selectbox("Select Seed Book", list(options.keys()))
            seed_id = options[selected_label]
            seed_info = engine.book_lookup[seed_id]

            # Highlight seed book
            with st.container(border=True):
                sc1, sc2 = st.columns([1, 5])
                with sc1:
                    st.image(seed_info.get("image_url") or FALLBACK_COVER, width=105)
                with sc2:
                    st.markdown(f"### {seed_info['title']}")
                    st.markdown(f"**Author:** {seed_info['authors']} | **Year:** {seed_info['original_publication_year']} | **Avg Rating:** ★ {seed_info['average_rating']:.2f}")
                    st.markdown(f"**Genres:** {seed_info['genres'].replace('|', ' • ')}")
                    st.caption(f"**Key Tags:** {seed_info.get('top_tags', '')}")

            st.markdown("#### Most Similar Books")
            sim_df = engine.recommend_similar_books(seed_id, top_n=6)
            cols = st.columns(3)
            for i, row in enumerate(sim_df.to_dict(orient="records")):
                with cols[i % 3]:
                    render_book_card(
                        row, db, user_id, user_ratings, reading_list_ids,
                        key_prefix="sim",
                        score_label=f"{row['similarity_pct']:.0f}% Similar",
                        reason=f"Shares themes & reader audience with \"{seed_info['title'][:35]}\"",
                    )

    # =======================================================================
    # TAB 4: Explore New Genres (Thesis Proposal Item #9)
    # =======================================================================
    with tab_explore:
        st.subheader("Explore New Genres — Expand Your Reading Horizons")
        st.caption(
            "Directly addresses Thesis Objective #9: exposes readers to acclaimed books outside their "
            "usual genres using cross-genre neural bridges so users avoid the 'filter bubble'."
        )

        new_df, discovered_genres = engine.recommend_new_genres(
            user_ratings=user_ratings,
            favorite_genres=favorite_genres,
            top_n=9,
        )

        if discovered_genres:
            st.success(f"**New Genres Curated For You:** {', '.join(discovered_genres)}")

        if new_df.empty:
            st.info("You have already explored almost every genre in our catalog!")
        else:
            cols = st.columns(3)
            for i, row in enumerate(new_df.to_dict(orient="records")):
                with cols[i % 3]:
                    render_book_card(
                        row, db, user_id, user_ratings, reading_list_ids,
                        key_prefix="explore",
                        score_label=f"Discovery {row['bridge_score']:.0f}%",
                        reason=row.get("reason", ""),
                    )

    # =======================================================================
    # TAB 5: My Profile & Dynamic SQLite History
    # =======================================================================
    with tab_profile:
        st.subheader(f"Reader Profile — {user['display_name']}")

        p1, p2 = st.columns([1.3, 1.7])
        with p1:
            st.markdown("#### Favorite Genres (Cold-Start & Profile Preferences)")
            updated_genres = st.multiselect(
                "Edit your favorite genres:",
                ALL_GENRES,
                default=[g for g in favorite_genres if g in ALL_GENRES],
            )
            if st.button("Save Genre Preferences", width="stretch"):
                db.update_favorite_genres(user_id, updated_genres)
                st.success("Preferences updated in SQLite database!")
                st.rerun()

            st.markdown("#### Saved Reading List")
            rl_df = db.get_reading_list_df(user_id)
            if rl_df.empty:
                st.caption("No books saved yet. Click '+ List' on any book card.")
            else:
                for row in rl_df.itertuples(index=False):
                    rc1, rc2 = st.columns([4, 1])
                    rc1.markdown(f"- **{row.title}** — *{row.authors}* ({row.primary_genre})")
                    if rc2.button("✕", key=f"rm_rl_{row.book_id}"):
                        db.toggle_reading_list(user_id, int(row.book_id))
                        st.rerun()

        with p2:
            st.markdown("#### Your Rating History (Stored in SQLite)")
            hist_df = db.get_user_ratings_df(user_id)
            if hist_df.empty:
                st.info("You haven't rated any books yet. Rate books in 'For You' or 'Browse & Rate' to personalize Collaborative Filtering!")
            else:
                # Genre breakdown bar chart
                genre_dist = hist_df["primary_genre"].value_counts()
                st.bar_chart(genre_dist)

                display_hist = hist_df[["title", "authors", "primary_genre", "rating"]].rename(
                    columns={"title": "Book Title", "authors": "Author", "primary_genre": "Genre", "rating": "Your Rating"}
                )
                st.dataframe(display_hist, width="stretch", hide_index=True)

                del_options = {f"{r.title} ({int(r.rating)}★)": int(r.book_id) for r in hist_df.itertuples(index=False)}
                del_pick = st.selectbox("Remove a rating:", list(del_options.keys()))
                if st.button("Delete Selected Rating"):
                    db.delete_rating(user_id, del_options[del_pick])
                    st.toast("Rating removed from SQLite.")
                    st.rerun()

    # =======================================================================
    # TAB 6: Evaluation Metrics & Chapter 4 Thesis Charts
    # =======================================================================
    with tab_eval:
        st.subheader("Offline Evaluation & Chapter 4 Results")
        stats = load_json_safe(REPORTS_DIR / "dataset_stats.json")
        eval_res = load_json_safe(REPORTS_DIR / "evaluation_results.json")

        if stats:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Catalog Books", f"{stats['catalog_books_count']:,}")
            k2.metric("CF Training Ratings", f"{stats['train_ratings_count']:,}")
            k3.metric("Held-Out Test Ratings", f"{stats['test_ratings_count']:,}")
            k4.metric("Matrix Sparsity", f"{stats['matrix_sparsity_pct']}%")

        if eval_res and "models" in eval_res:
            st.markdown("#### Head-to-Head Model Comparison Table")
            rows = []
            for model_name, metrics in eval_res["models"].items():
                rows.append({
                    "Model": model_name,
                    "RMSE ↓": metrics["rmse"],
                    "MAE ↓": metrics["mae"],
                    "Precision@10 ↑": metrics["precision_at_10"],
                    "Recall@10 ↑": metrics["recall_at_10"],
                    "NDCG@10 ↑": metrics["ndcg_at_10"],
                    "Coverage (%) ↑": metrics["catalog_coverage_pct"],
                    "Avg Genres / Top-10": metrics["avg_unique_genres_top10"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            proto = eval_res.get("evaluation_protocol", {})
            st.caption(
                f"Evaluation protocol: RMSE & MAE computed over {proto.get('test_ratings_evaluated', 0):,} held-out test ratings "
                f"(per-user 80/20 split). Ranking metrics evaluated on {proto.get('ranking_users_sampled', 0)} sampled active users "
                f"(Top-{proto.get('top_k', 10)}, relevant threshold ≥ {proto.get('relevant_threshold', 4.0)}★)."
            )

        st.divider()
        st.markdown("#### Publication-Ready Figures (Saved in `reports/figures/`)")
        charts = [
            ("01_eda_ratings_and_genres.png", "Figure 1: Dataset Exploratory Analysis — Rating Distribution & Top Literary Genres"),
            ("02_tf_training_curve.png", "Figure 2: TensorFlow Neural Collaborative Filtering — Training vs. Validation RMSE"),
            ("03_accuracy_comparison.png", "Figure 3: Prediction Error Comparison — RMSE & MAE Across All 5 Models"),
            ("04_ranking_metrics_comparison.png", "Figure 4: Top-10 Ranking Quality — Precision@10, Recall@10, and NDCG@10"),
            ("05_coverage_and_diversity.png", "Figure 5: Beyond-Accuracy — Catalog Coverage & Genre Diversity"),
        ]
        for fname, caption in charts:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
