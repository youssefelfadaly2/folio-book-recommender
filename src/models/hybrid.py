"""
Hybrid Book Recommendation Engine + Cold-Start Handler + New Genre Explorer.

Combines three complementary recommendation models:
1. Content-Based Filtering (Scikit-learn TF-IDF + Cosine Similarity)
2. Collaborative Filtering (Scikit-learn TruncatedSVD Matrix Factorization)
3. Neural Collaborative Filtering (TensorFlow/Keras Embeddings + MLP)

Key thesis features implemented here:
- Dynamic Cold-Start Adaptation: adjusts model weights smoothly based on how many
  ratings the user has provided (0 ratings -> Cold Start; 1-4 -> Warm-Up; 5+ -> Full Hybrid).
- Transparent Explanations: tells the user WHY each book was recommended.
- New Genre Discovery (Thesis Description Item #9): recommends high-quality books
  from genres the user has NOT yet explored using cross-genre bridges.
"""

from typing import Optional
import numpy as np
import pandas as pd

from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridBookRecommender:
    """Unified recommendation service powering the Streamlit UI and thesis evaluation."""

    def __init__(
        self,
        books_df: pd.DataFrame,
        content_model: ContentBasedRecommender,
        svd_model: SVDCollaborativeRecommender,
        tf_model: NeuralCollaborativeRecommender,
    ):
        self.books_df = books_df.sort_values("book_id").reset_index(drop=True)
        self.book_lookup = self.books_df.set_index("book_id").to_dict(orient="index")
        self.book_ids = self.books_df["book_id"].astype(int).values
        self.book_id_to_pos = {int(b): i for i, b in enumerate(self.book_ids)}

        self.content_model = content_model
        self.svd_model = svd_model
        self.tf_model = tf_model

    @staticmethod
    def get_dynamic_weights(n_ratings: int) -> tuple[float, float, float, str]:
        """
        Return (w_content, w_tf_ncf, w_svd, mode_label) based on user interaction count.
        Solves the Cold Start problem smoothly as the user interacts with the app.
        """
        if n_ratings == 0:
            return 1.00, 0.00, 0.00, "Cold Start Mode (Content-Based + Selected Genres)"
        if n_ratings < 5:
            return 0.65, 0.20, 0.15, f"Warm-Up Hybrid Mode ({n_ratings} ratings — Content-led + CF)"
        return 0.45, 0.35, 0.20, f"Full AI Hybrid Mode ({n_ratings} ratings — 45% Content + 35% TensorFlow NCF + 20% SVD)"

    def _map_dict_to_catalog_array(self, score_dict: dict[int, float], default_val: float) -> np.ndarray:
        arr = np.full(len(self.book_ids), default_val, dtype=np.float32)
        for bid, val in score_dict.items():
            pos = self.book_id_to_pos.get(bid)
            if pos is not None:
                arr[pos] = float(val)
        return arr

    def _build_explanation(
        self,
        book_id: int,
        user_ratings: dict[int, float],
        favorite_genres: list[str],
        algorithm: str,
        tf_pred: Optional[float] = None,
    ) -> str:
        info = self.book_lookup.get(book_id, {})
        book_genres = [g for g in str(info.get("genres", "")).split("|") if g]
        reasons = []

        matched_genres = [g for g in book_genres if g in favorite_genres]
        if matched_genres:
            reasons.append(f"Matches your interest in {', '.join(matched_genres[:2])}")

        similar_seed = self.content_model.explain_match(user_ratings, book_id)
        if similar_seed is not None and similar_seed in self.book_lookup:
            seed_title = self.book_lookup[similar_seed]["title"]
            if len(seed_title) > 36:
                seed_title = seed_title[:33] + "..."
            reasons.append(f"Similar to \"{seed_title}\"")

        if algorithm in ("hybrid", "tf_ncf") and tf_pred is not None and len(user_ratings) > 0:
            reasons.append(f"Neural CF predicted {tf_pred:.1f}/5.0")
        elif book_id > 10000 and len(user_ratings) > 0:
            reasons.append("Modern bestseller matched via Content-Based Item Cold-Start")
        elif algorithm == "svd" and len(user_ratings) > 0:
            reasons.append("Recommended by readers with similar rating patterns")

        if not reasons:
            reasons.append(f"Highly rated in {info.get('primary_genre', 'Fiction')} ({info.get('average_rating', 4.0):.2f} avg)")

        return ". ".join(reasons[:2])

    def recommend(
        self,
        user_ratings: dict[int, float],
        favorite_genres: Optional[list[str]] = None,
        algorithm: str = "hybrid",
        top_n: int = 12,
        genre_filter: Optional[str] = None,
        exclude_ids: Optional[set[int]] = None,
    ) -> tuple[pd.DataFrame, str]:
        """
        Generate personalized recommendations using the chosen algorithm:
        - 'hybrid': Dynamic combination of Content-Based + TensorFlow NCF + Scikit-learn SVD
        - 'content': Scikit-learn TF-IDF + Cosine Similarity
        - 'tf_ncf': TensorFlow/Keras Neural Collaborative Filtering
        - 'svd': Scikit-learn TruncatedSVD Matrix Factorization
        - 'popular': Bayesian Weighted Popularity Baseline
        """
        favorite_genres = favorite_genres or []
        n_ratings = len(user_ratings)
        n_books = len(self.book_ids)

        content_scores = self.content_model.score_all_for_user(user_ratings, favorite_genres)
        tf_pred_dict = self.tf_model.predict_all_for_live_user(user_ratings) if n_ratings > 0 else {}
        svd_pred_dict = self.svd_model.predict_all_for_live_user(user_ratings) if n_ratings > 0 else {}

        # Item Cold-Start handling: newly added modern books not in 2017 CF training history
        # gracefully fall back to their Content-Based relevance instead of being penalized
        tf_in_cf = np.array([int(b) in tf_pred_dict for b in self.book_ids], dtype=bool)
        svd_in_cf = np.array([int(b) in svd_pred_dict for b in self.book_ids], dtype=bool)

        tf_arr = self._map_dict_to_catalog_array(tf_pred_dict, self.tf_model.global_mean)
        svd_arr = self._map_dict_to_catalog_array(svd_pred_dict, self.svd_model.global_mean)

        # Normalize scores strictly across UNRATED candidate items so already-rated self-matches
        # do not compress unrated content scores relative to CF models
        excluded = set(user_ratings.keys()) | (exclude_ids or set())
        cand_mask = np.array([int(b) not in excluded for b in self.book_ids], dtype=bool)

        def _norm_candidates(arr: np.ndarray) -> np.ndarray:
            if not cand_mask.any():
                return np.zeros_like(arr, dtype=np.float32)
            vals = arr[cand_mask]
            lo, hi = float(vals.min()), float(vals.max())
            if hi - lo < 1e-8:
                return np.zeros_like(arr, dtype=np.float32)
            return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

        content_norm = _norm_candidates(content_scores)
        tf_norm = _norm_candidates(tf_arr) if tf_pred_dict else np.zeros(n_books, dtype=np.float32)
        svd_norm = _norm_candidates(svd_arr) if svd_pred_dict else np.zeros(n_books, dtype=np.float32)

        if tf_pred_dict:
            tf_norm = np.where(tf_in_cf, tf_norm, content_norm)
        if svd_pred_dict:
            svd_norm = np.where(svd_in_cf, svd_norm, content_norm)

        if algorithm == "popular":
            final_scores = self.content_model.bayesian_quality.copy()
            strategy_note = "Popularity Baseline (Bayesian Weighted Average Rating)"
        elif algorithm == "content":
            final_scores = content_norm.copy()
            strategy_note = (
                "Content-Based Filtering (Scikit-learn TF-IDF + Cosine Similarity)"
                if n_ratings > 0
                else "Content-Based Filtering — Cold Start Genre Profile"
            )
        elif algorithm == "tf_ncf":
            if n_ratings == 0:
                final_scores = content_norm.copy()
                strategy_note = "Cold Start Fallback: Rate at least 1 book to activate TensorFlow Neural CF"
            else:
                final_scores = tf_norm.copy()
                strategy_note = "Neural Collaborative Filtering (TensorFlow / Keras Embeddings)"
        elif algorithm == "svd":
            if n_ratings == 0:
                final_scores = content_norm.copy()
                strategy_note = "Cold Start Fallback: Rate at least 1 book to activate Scikit-learn SVD"
            else:
                final_scores = svd_norm.copy()
                strategy_note = "Collaborative Filtering (Scikit-learn TruncatedSVD Matrix Factorization)"
        else:
            # Hybrid (default)
            w_cb, w_tf, w_svd, strategy_note = self.get_dynamic_weights(n_ratings)
            final_scores = (w_cb * content_norm) + (w_tf * tf_norm) + (w_svd * svd_norm)

        # Apply exclusions (already-rated books & optional extra exclusions)
        for bid in excluded:
            pos = self.book_id_to_pos.get(bid)
            if pos is not None:
                final_scores[pos] = -1.0

        # Optional genre filter
        if genre_filter and genre_filter != "All Genres":
            mask = self.books_df["genres"].str.contains(genre_filter, regex=False, na=False).values
            final_scores = np.where(mask, final_scores, -1.0)

        valid_count = int(np.sum(final_scores >= 0))
        k = min(top_n, valid_count)
        if k == 0:
            return pd.DataFrame(), strategy_note

        top_pos = np.argpartition(-final_scores, k - 1)[:k]
        top_pos = top_pos[np.argsort(-final_scores[top_pos])]

        rows = []
        for pos in top_pos:
            bid = int(self.book_ids[pos])
            row = dict(self.book_lookup[bid])
            row["book_id"] = bid
            row["match_score"] = round(float(np.clip(final_scores[pos], 0.0, 1.0)) * 100.0, 1)
            tf_p = tf_pred_dict.get(bid)
            row["predicted_rating"] = round(float(tf_p), 2) if tf_p is not None else round(float(row["average_rating"]), 2)
            row["reason"] = self._build_explanation(bid, user_ratings, favorite_genres, algorithm, tf_p)
            rows.append(row)

        return pd.DataFrame(rows), strategy_note

    def recommend_similar_books(self, book_id: int, top_n: int = 8) -> pd.DataFrame:
        """Item-to-Item book discovery combining TF-IDF similarity and learned neural embeddings."""
        cb_sims = self.content_model.get_similar_books(book_id, top_n=top_n * 3)
        if not cb_sims:
            return pd.DataFrame()

        # Blend with TensorFlow book-embedding cosine similarity when available
        tf_idx = self.tf_model.book_id_to_idx.get(book_id, -1)
        tf_emb = self.tf_model.book_embeddings_norm
        results = []

        for cand_id, cb_sim in cb_sims:
            score = cb_sim
            c_tf_idx = self.tf_model.book_id_to_idx.get(cand_id, -1)
            if tf_idx >= 0 and c_tf_idx >= 0:
                neural_sim = float(np.dot(tf_emb[tf_idx], tf_emb[c_tf_idx]))
                score = 0.65 * cb_sim + 0.35 * max(0.0, neural_sim)
            info = dict(self.book_lookup[cand_id])
            info["book_id"] = cand_id
            info["similarity_pct"] = round(min(99.0, max(10.0, score * 100.0)), 1)
            results.append(info)

        results.sort(key=lambda x: x["similarity_pct"], reverse=True)
        return pd.DataFrame(results[:top_n])

    def recommend_new_genres(
        self,
        user_ratings: dict[int, float],
        favorite_genres: Optional[list[str]] = None,
        top_n: int = 8,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Thesis Description Item #9: Expose readers to NEW genres outside their comfort zone.
        Finds books from unexplored genres that have strong cross-genre bridges (shared latent
        audience via TensorFlow embeddings + overlapping themes via TF-IDF + high quality).
        """
        favorite_genres = favorite_genres or []

        # Determine genres the user already knows (favorite genres + primary genres of rated books)
        known_genres = set(favorite_genres)
        for bid in user_ratings.keys():
            if bid in self.book_lookup:
                known_genres.add(self.book_lookup[bid]["primary_genre"])

        # Base taste signal
        content_scores = self.content_model.score_all_for_user(user_ratings, favorite_genres)
        quality = self.content_model.bayesian_quality

        if user_ratings:
            tf_dict = self.tf_model.predict_all_for_live_user(user_ratings)
            tf_arr = _minmax_norm(self._map_dict_to_catalog_array(tf_dict, self.tf_model.global_mean))
            bridge_score = 0.45 * tf_arr + 0.25 * content_scores + 0.30 * quality
        else:
            bridge_score = 0.45 * content_scores + 0.55 * quality

        # Mask out already-rated books AND books whose primary genre is already known
        excluded = set(user_ratings.keys())
        unexplored_mask = ~self.books_df["primary_genre"].isin(known_genres) & (
            self.books_df["primary_genre"] != "General Fiction"
        )
        candidate_scores = np.where(unexplored_mask.values, bridge_score, -1.0)
        for bid in excluded:
            pos = self.book_id_to_pos.get(bid)
            if pos is not None:
                candidate_scores[pos] = -1.0

        # Enforce genre diversity: pick at most 2 books per unexplored genre
        order = np.argsort(-candidate_scores)
        picked = []
        per_genre_count: dict[str, int] = {}

        for pos in order:
            if candidate_scores[pos] < 0:
                break
            bid = int(self.book_ids[pos])
            info = dict(self.book_lookup[bid])
            pg = info["primary_genre"]
            if per_genre_count.get(pg, 0) >= 2:
                continue
            per_genre_count[pg] = per_genre_count.get(pg, 0) + 1
            info["book_id"] = bid
            info["bridge_score"] = round(float(np.clip(candidate_scores[pos], 0.0, 1.0)) * 100.0, 1)
            info["reason"] = f"New genre for you ({pg}). Acclaimed crossover pick ({info['average_rating']:.2f} avg)"
            picked.append(info)
            if len(picked) >= top_n:
                break

        discovered_genres = sorted(per_genre_count.keys())
        return pd.DataFrame(picked), discovered_genres
