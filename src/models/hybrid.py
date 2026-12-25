"""
Hybrid Book Recommendation Engine + Cold-Start Handler + New Genre Explorer.

Combines three complementary recommendation models:
1. Content-Based Filtering (Scikit-learn TF-IDF + Cosine Similarity)
2. Collaborative Filtering (Scikit-learn TruncatedSVD Matrix Factorization + Online Ridge)
3. Neural Collaborative Filtering (TensorFlow/Keras Learned Book Embeddings + Biases)

Key engineering guarantees:
- Honest CF-support counting: dynamic stage & weights check how many rated books actually
  exist in the CF training matrix (preventing empty-CF / zero-score defects when a user
  rates only newly added modern titles).
- Strict estimator attribution: each algorithm returns ONLY its own predicted star rating
  (never substituting TensorFlow predictions on the SVD screen or catalog averages as model estimates).
- Tie-free deterministic ranking: ranks on raw unclipped scores with stable book_id tie-breaks.
- Transparent explanations: never cites disliked (< 3.5 star) books as positive matches, and
  uses clearly non-personal wording for the popularity baseline.
"""

from typing import Optional
import numpy as np
import pandas as pd

from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender


def _norm_masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Min-max normalize arr strictly using elements where mask is True."""
    if not mask.any():
        return np.zeros_like(arr, dtype=np.float32)
    vals = arr[mask]
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


class HybridBookRecommender:
    """Unified recommendation service powering the Folio REST API and offline evaluation."""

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

    def count_supported_cf_ratings(self, user_ratings: dict[int, float]) -> int:
        """Count how many rated books exist inside the collaborative training matrices."""
        return sum(
            1
            for bid in user_ratings.keys()
            if int(bid) in self.tf_model.book_id_to_idx and int(bid) in self.svd_model.book_id_to_idx
        )

    @staticmethod
    def get_dynamic_weights(
        n_ratings: int,
        n_cf_ratings: Optional[int] = None,
    ) -> tuple[float, float, float, str, str]:
        """
        Return (w_content, w_tf_ncf, w_svd, mode_label, stage_key).
        Uses CF-supported ratings so modern-only histories cleanly fall back to Content-Based.
        """
        cf_count = n_ratings if n_cf_ratings is None else n_cf_ratings
        if n_ratings == 0:
            return (
                1.00, 0.00, 0.00,
                "Cold Start Mode (Content-Based + Selected Genres)",
                "cold_start",
            )
        if cf_count == 0:
            return (
                1.00, 0.00, 0.00,
                f"Content-Based Fallback ({n_ratings} rated titles outside CF matrix)",
                "cold_start",
            )
        if cf_count < 5:
            return (
                0.65, 0.20, 0.15,
                f"Warm-Up Hybrid Mode ({cf_count} CF-supported ratings — 65% Content + 20% Neural + 15% SVD)",
                "warm_up",
            )
        return (
            0.45, 0.35, 0.20,
            f"Full AI Hybrid Mode ({cf_count} CF-supported ratings — 45% Content + 35% Neural + 20% SVD)",
            "full_hybrid",
        )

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
        estimator_pred: Optional[float],
        n_cf_ratings: int,
    ) -> str:
        info = self.book_lookup.get(book_id, {})
        avg_r = float(info.get("average_rating", 4.0))
        pg = str(info.get("primary_genre", "Fiction"))

        # Popularity baseline is strictly non-personal
        if algorithm == "popular":
            return f"Top-rated catalog book in {pg} ({avg_r:.2f} community average)"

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

        if algorithm == "tf_ncf" and estimator_pred is not None and n_cf_ratings > 0:
            reasons.append(f"Neural embedding estimate: {estimator_pred:.1f}/5.0")
        elif algorithm == "svd" and estimator_pred is not None and n_cf_ratings > 0:
            reasons.append(f"SVD collaborative estimate: {estimator_pred:.1f}/5.0")
        elif algorithm == "hybrid" and estimator_pred is not None and n_cf_ratings > 0:
            reasons.append(f"Hybrid collaborative signal ({estimator_pred:.1f}/5.0)")
        elif n_cf_ratings == 0 and len(user_ratings) > 0:
            reasons.append("Matched via Content-Based fallback (rated titles outside CF matrix)")
        elif book_id not in self.tf_model.book_id_to_idx and n_cf_ratings > 0:
            reasons.append("Matched via Content-Based Item Cold-Start fallback")

        if not reasons:
            reasons.append(f"Well-rated pick in {pg} ({avg_r:.2f} community avg)")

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
        Generate recommendations using the chosen algorithm:
        - 'hybrid': Dynamic blend of Content-Based + Neural CF + Sklearn SVD
        - 'content': Scikit-learn TF-IDF + Cosine Similarity
        - 'tf_ncf': Live TensorFlow Learned Book Embeddings + Biases
        - 'svd': Scikit-learn TruncatedSVD + Online Ridge Folding-In
        - 'popular': Non-personalized Bayesian Quality & Popularity Baseline
        """
        favorite_genres = favorite_genres or []
        n_ratings = len(user_ratings)
        n_cf_ratings = self.count_supported_cf_ratings(user_ratings)
        n_books = len(self.book_ids)
        excluded = set(user_ratings.keys()) | (exclude_ids or set())

        # Compute content scores normalized on eligible unseen books
        content_scores = self.content_model.score_all_for_user(
            user_ratings, favorite_genres, exclude_ids=excluded
        )

        # Compute raw unclipped CF scores ONLY when user has CF-supported ratings
        tf_raw_dict = self.tf_model.predict_all_for_live_user(user_ratings, clip=False) if n_cf_ratings > 0 else {}
        svd_raw_dict = self.svd_model.predict_all_for_live_user(user_ratings, clip=False) if n_cf_ratings > 0 else {}

        cand_mask = np.array([int(b) not in excluded for b in self.book_ids], dtype=bool)
        if genre_filter and genre_filter != "All Genres":
            genre_mask = self.books_df["genres"].str.contains(genre_filter, regex=False, na=False).values
            cand_mask = cand_mask & genre_mask

        tf_in_cf = np.array([int(b) in tf_raw_dict for b in self.book_ids], dtype=bool)
        svd_in_cf = np.array([int(b) in svd_raw_dict for b in self.book_ids], dtype=bool)

        tf_raw_arr = self._map_dict_to_catalog_array(tf_raw_dict, self.tf_model.global_mean)
        svd_raw_arr = self._map_dict_to_catalog_array(svd_raw_dict, self.svd_model.global_mean)

        # Normalize strictly on valid supported unseen items (excluding placeholder global means)
        content_norm = _norm_masked(content_scores, cand_mask)
        tf_norm = _norm_masked(tf_raw_arr, cand_mask & tf_in_cf) if tf_raw_dict else np.zeros(n_books, dtype=np.float32)
        svd_norm = _norm_masked(svd_raw_arr, cand_mask & svd_in_cf) if svd_raw_dict else np.zeros(n_books, dtype=np.float32)

        # Item Cold-Start substitution: books outside CF history use their content rank when blending
        if tf_raw_dict:
            tf_blended = np.where(tf_in_cf, tf_norm, content_norm)
        else:
            tf_blended = content_norm
        if svd_raw_dict:
            svd_blended = np.where(svd_in_cf, svd_norm, content_norm)
        else:
            svd_blended = content_norm

        model_source = algorithm
        if algorithm == "popular":
            final_scores = self.content_model.bayesian_quality.copy()
            strategy_note = "Top-Rated Baseline (Non-Personalized Bayesian Quality & Popularity)"
        elif algorithm == "content":
            final_scores = content_norm.copy()
            strategy_note = (
                "Content-Based Filtering (Scikit-learn TF-IDF + Cosine Similarity)"
                if n_ratings > 0
                else "Content-Based Filtering — Cold Start Genre Profile"
            )
        elif algorithm == "tf_ncf":
            if n_cf_ratings == 0:
                final_scores = content_norm.copy()
                model_source = "content_fallback"
                strategy_note = (
                    "Content-Based Fallback: Rate at least 1 core catalog book to activate Neural CF"
                    if n_ratings > 0
                    else "Cold Start Fallback: Rate at least 1 book to activate Neural CF"
                )
            else:
                # Rank strictly on raw unclipped neural scores for supported items; put unsupported items below
                final_scores = np.where(tf_in_cf, tf_norm, -0.5)
                strategy_note = "Live Neural Embeddings (TensorFlow Book Embeddings + Biases)"
        elif algorithm == "svd":
            if n_cf_ratings == 0:
                final_scores = content_norm.copy()
                model_source = "content_fallback"
                strategy_note = (
                    "Content-Based Fallback: Rate at least 1 core catalog book to activate Sklearn SVD"
                    if n_ratings > 0
                    else "Cold Start Fallback: Rate at least 1 book to activate Sklearn SVD"
                )
            else:
                final_scores = np.where(svd_in_cf, svd_norm, -0.5)
                strategy_note = "Live Collaborative Filtering (Scikit-learn TruncatedSVD + Online Ridge)"
        else:
            # Hybrid (default)
            w_cb, w_tf, w_svd, strategy_note, _ = self.get_dynamic_weights(n_ratings, n_cf_ratings)
            if n_cf_ratings == 0:
                final_scores = content_norm.copy()
                model_source = "content_fallback" if n_ratings > 0 else "cold_start"
            else:
                final_scores = (w_cb * content_norm) + (w_tf * tf_blended) + (w_svd * svd_blended)

        # Mask out excluded / non-matching books
        final_scores = np.where(cand_mask, final_scores, -2.0)

        # Use raw unclipped estimator scores as primary rank key for pure CF tabs to eliminate ties
        if algorithm == "tf_ncf" and n_cf_ratings > 0:
            rank_key = np.where(cand_mask & tf_in_cf, tf_raw_arr, -1e9)
        elif algorithm == "svd" and n_cf_ratings > 0:
            rank_key = np.where(cand_mask & svd_in_cf, svd_raw_arr, -1e9)
        else:
            rank_key = final_scores

        eligible_pos = np.where(rank_key > -1.0)[0]
        if len(eligible_pos) == 0:
            return pd.DataFrame(), strategy_note

        # Deterministic sort: highest raw score first, break ties by lowest book_id
        order = np.lexsort((self.book_ids[eligible_pos], -rank_key[eligible_pos]))
        top_pos = eligible_pos[order[: min(top_n, len(eligible_pos))]]

        rows = []
        for pos in top_pos:
            bid = int(self.book_ids[pos])
            row = dict(self.book_lookup[bid])
            row["book_id"] = bid
            row["model_source"] = model_source
            row["relative_score"] = round(float(np.clip(final_scores[pos], 0.0, 1.0)) * 100.0, 1)
            row["match_score"] = row["relative_score"]

            # Strict estimator attribution: return ONLY the selected estimator's clipped prediction
            tf_est = float(np.clip(tf_raw_dict[bid], 1.0, 5.0)) if bid in tf_raw_dict else None
            svd_est = float(np.clip(svd_raw_dict[bid], 1.0, 5.0)) if bid in svd_raw_dict else None
            if algorithm == "svd" and n_cf_ratings > 0:
                est_pred = svd_est
            elif algorithm == "tf_ncf" and n_cf_ratings > 0:
                est_pred = tf_est
            elif algorithm == "hybrid" and n_cf_ratings > 0 and tf_est is not None and svd_est is not None:
                est_pred = 0.64 * tf_est + 0.36 * svd_est
            else:
                est_pred = None

            row["predicted_rating"] = round(est_pred, 2) if est_pred is not None else None
            row["reason"] = self._build_explanation(
                bid, user_ratings, favorite_genres, algorithm, est_pred, n_cf_ratings
            )
            rows.append(row)

        return pd.DataFrame(rows), strategy_note

    def recommend_similar_books(self, book_id: int, top_n: int = 8) -> pd.DataFrame:
        """Item-to-Item book discovery combining TF-IDF similarity and learned neural embeddings."""
        cb_sims = self.content_model.get_similar_books(book_id, top_n=top_n * 3)
        if not cb_sims:
            return pd.DataFrame()

        tf_idx = self.tf_model.book_id_to_idx.get(book_id, -1)
        tf_emb = self.tf_model.book_embeddings_norm
        results = []

        for cand_id, cb_sim in cb_sims:
            raw_score = float(cb_sim)
            c_tf_idx = self.tf_model.book_id_to_idx.get(cand_id, -1)
            if tf_idx >= 0 and c_tf_idx >= 0:
                neural_sim = float(np.dot(tf_emb[tf_idx], tf_emb[c_tf_idx]))
                raw_score = 0.65 * raw_score + 0.35 * max(0.0, neural_sim)
            info = dict(self.book_lookup[cand_id])
            info["book_id"] = cand_id
            info["_raw_sim"] = raw_score
            info["similarity_pct"] = round(min(99.0, max(1.0, raw_score * 100.0)), 1)
            results.append(info)

        # Sort strictly by raw unrounded similarity, breaking ties by stable book_id
        results.sort(key=lambda x: (-x["_raw_sim"], x["book_id"]))
        for r in results:
            r.pop("_raw_sim", None)
        return pd.DataFrame(results[:top_n])

    def recommend_new_genres(
        self,
        user_ratings: dict[int, float],
        favorite_genres: Optional[list[str]] = None,
        top_n: int = 8,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Proposal Item #9: Expose readers to NEW genres outside their comfort zone.
        Excludes all primary genres already in user's favorite genres or rating history,
        and caps each newly discovered genre at 2 recommendations for balanced variety.
        """
        favorite_genres = favorite_genres or []
        n_cf_ratings = self.count_supported_cf_ratings(user_ratings)
        excluded = set(user_ratings.keys())

        known_genres = set(favorite_genres)
        for bid in user_ratings.keys():
            if bid in self.book_lookup:
                known_genres.add(self.book_lookup[bid]["primary_genre"])

        unexplored_mask = (
            ~self.books_df["primary_genre"].isin(known_genres).values
            & (self.books_df["primary_genre"].values != "General Fiction")
            & np.array([int(b) not in excluded for b in self.book_ids], dtype=bool)
        )

        content_scores = self.content_model.score_all_for_user(
            user_ratings, favorite_genres, exclude_ids=excluded
        )
        content_norm = _norm_masked(content_scores, unexplored_mask)
        quality = self.content_model.bayesian_quality

        if n_cf_ratings > 0:
            tf_dict = self.tf_model.predict_all_for_live_user(user_ratings, clip=False)
            tf_in_cf = np.array([int(b) in tf_dict for b in self.book_ids], dtype=bool)
            tf_arr = self._map_dict_to_catalog_array(tf_dict, self.tf_model.global_mean)
            tf_norm = _norm_masked(tf_arr, unexplored_mask & tf_in_cf)
            tf_signal = np.where(tf_in_cf, tf_norm, content_norm)
            bridge_score = 0.45 * tf_signal + 0.25 * content_norm + 0.30 * quality
        else:
            bridge_score = 0.45 * content_norm + 0.55 * quality

        candidate_scores = np.where(unexplored_mask, bridge_score, -1.0)
        eligible_pos = np.where(candidate_scores >= 0)[0]
        if len(eligible_pos) == 0:
            return pd.DataFrame(), []

        order = np.lexsort((self.book_ids[eligible_pos], -candidate_scores[eligible_pos]))
        picked = []
        per_genre_count: dict[str, int] = {}

        for pos in eligible_pos[order]:
            bid = int(self.book_ids[pos])
            info = dict(self.book_lookup[bid])
            pg = info["primary_genre"]
            if per_genre_count.get(pg, 0) >= 2:
                continue
            per_genre_count[pg] = per_genre_count.get(pg, 0) + 1
            info["book_id"] = bid
            info["bridge_score"] = round(float(np.clip(candidate_scores[pos], 0.0, 1.0)) * 100.0, 1)
            info["reason"] = f"New genre for you ({pg}). Acclaimed crossover pick ({info['average_rating']:.2f} community avg)"
            picked.append(info)
            if len(picked) >= top_n:
                break

        discovered_genres = sorted(per_genre_count.keys())
        return pd.DataFrame(picked), discovered_genres
