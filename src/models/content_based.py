"""
Content-Based Filtering Model (Scikit-learn TF-IDF + Cosine Similarity).

How it works:
1. Combines each book's genres, cleaned author tokens, topical tags, and title
   into a single rich text document ("feature soup").
2. Transforms all 10,000 books into a TF-IDF vector space using Scikit-learn.
3. Supports:
   - Item-to-Item Similarity: finds books most similar to a chosen book.
   - Personalized User Profile: builds a weighted TF-IDF preference vector from a
     user's rated books (and/or selected Cold-Start genres) and ranks all books by
     cosine similarity + Bayesian quality score.
   - Rating Prediction: estimates how a user would rate a candidate book based on
     similarity to books they already rated (enabling RMSE/MAE evaluation).
"""

import re
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import MODELS_DIR, TFIDF_MAX_FEATURES


def _clean_author_tokens(authors: str) -> str:
    """Turn 'J.K. Rowling, Mary GrandPré' into distinct tokens 'j_k_rowling mary_grandpre'."""
    parts = [a.strip().lower() for a in str(authors).split(",") if a.strip()]
    tokens = []
    for p in parts:
        tok = re.sub(r"[^a-z0-9]+", "_", p).strip("_")
        if tok:
            tokens.append(f"author_{tok}")
    return " ".join(tokens)


def _clean_genre_tokens(genres_str: str) -> str:
    """Turn 'Fantasy|Science Fiction' into 'genre_fantasy genre_science_fiction'."""
    parts = [g.strip().lower() for g in str(genres_str).split("|") if g.strip()]
    tokens = []
    for g in parts:
        tok = re.sub(r"[^a-z0-9]+", "_", g).strip("_")
        if tok:
            tokens.append(f"genre_{tok}")
    return " ".join(tokens)


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity book recommender built with Scikit-learn."""

    def __init__(self, max_features: int = TFIDF_MAX_FEATURES):
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.book_ids: np.ndarray = np.array([], dtype=int)
        self.book_id_to_idx: dict[int, int] = {}
        self.bayesian_quality: np.ndarray = np.array([], dtype=float)
        self.recency_score: np.ndarray = np.array([], dtype=float)
        self.book_avg_rating: np.ndarray = np.array([], dtype=float)
        self.global_mean: float = 4.0

    @staticmethod
    def _build_feature_soup(books_df: pd.DataFrame) -> list[str]:
        """Create weighted text representation per book emphasizing genres, authors, and tags."""
        soups = []
        for row in books_df.itertuples(index=False):
            g_tok = _clean_genre_tokens(row.genres)
            a_tok = _clean_author_tokens(row.authors)
            tags = str(row.top_tags or "")
            title = str(row.title or "")
            # Repeat genres & author to give them higher discriminative weight than noisy title words
            soup = f"{g_tok} {g_tok} {g_tok} {a_tok} {a_tok} {tags} {tags} {title}"
            soups.append(soup)
        return soups

    def fit(self, books_df: pd.DataFrame) -> "ContentBasedRecommender":
        """Fit TF-IDF vectorizer on all catalog books and precompute Bayesian quality scores."""
        books_df = books_df.sort_values("book_id").reset_index(drop=True)
        self.book_ids = books_df["book_id"].astype(int).values
        self.book_id_to_idx = {int(bid): idx for idx, bid in enumerate(self.book_ids)}

        soups = self._build_feature_soup(books_df)
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(soups)

        # Bayesian weighted rating + log-popularity balance so iconic global hits rank cleanly
        C = float(books_df["average_rating"].mean())
        m = float(books_df["ratings_count"].quantile(0.65))
        v = books_df["ratings_count"].astype(float).values
        R = books_df["average_rating"].astype(float).values
        self.global_mean = C
        self.book_avg_rating = R
        wr = (v / (v + m)) * R + (m / (v + m)) * C
        wr_norm = (wr - wr.min()) / (wr.max() - wr.min() + 1e-8)

        log_pop = np.log1p(np.maximum(0.0, v))
        pop_norm = (log_pop - log_pop.min()) / (log_pop.max() - log_pop.min() + 1e-8)
        self.bayesian_quality = 0.58 * wr_norm + 0.42 * pop_norm

        # Smooth modern recency score [0, 1] used gently during Cold-Start onboarding
        years = books_df["original_publication_year"].astype(float).values
        self.recency_score = np.clip((years - 1995.0) / 30.0, 0.0, 1.0)

        print(f"[ContentBased] Fitted TF-IDF matrix: shape={self.tfidf_matrix.shape}")
        return self

    def get_similar_books(self, book_id: int, top_n: int = 10) -> list[tuple[int, float]]:
        """Item-to-Item recommendation: return top_n most similar (book_id, similarity_score)."""
        if book_id not in self.book_id_to_idx:
            return []
        idx = self.book_id_to_idx[book_id]
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        sims[idx] = -1.0  # Exclude the query book itself

        top_indices = np.argpartition(-sims, top_n)[:top_n]
        top_indices = top_indices[np.argsort(-sims[top_indices])]
        return [(int(self.book_ids[i]), float(sims[i])) for i in top_indices]

    def score_all_for_user(
        self,
        user_ratings: dict[int, float],
        favorite_genres: Optional[list[str]] = None,
    ) -> np.ndarray:
        """
        Compute normalized content relevance score [0, 1] across ALL catalog books.
        Handles both active users (weighted profile of rated books) and Cold Start users
        (genre onboarding vector + Bayesian quality).
        """
        n_books = len(self.book_ids)
        profile_vec = np.zeros((1, self.tfidf_matrix.shape[1]), dtype=np.float32)
        has_signal = False

        # 1. Build preference vector from rated books (fast vectorized sparse weighted sum)
        valid_rated = [(bid, r) for bid, r in user_ratings.items() if bid in self.book_id_to_idx]
        if valid_rated:
            idxs = [self.book_id_to_idx[bid] for bid, _ in valid_rated]
            weights = np.array(
                [float(r) - 2.8 if abs(float(r) - 2.8) >= 0.05 else 0.2 for _, r in valid_rated],
                dtype=np.float32,
            )
            weighted_sum = weights @ self.tfidf_matrix[idxs]
            profile_vec += np.asarray(weighted_sum, dtype=np.float32).reshape(1, -1)
            has_signal = True

        # 2. Blend selected favorite genres (critical for Cold Start & low-history users)
        if favorite_genres:
            genre_query = " ".join([_clean_genre_tokens("|".join(favorite_genres))] * 3)
            # Also include raw genre words so tags align naturally
            genre_query += " " + " ".join(favorite_genres)
            g_vec = self.vectorizer.transform([genre_query]).toarray().astype(np.float32)
            # Stronger weight when user has 0 or few ratings
            genre_weight = 2.0 if len(valid_rated) == 0 else max(0.35, 1.5 / (1 + len(valid_rated)))
            profile_vec += genre_weight * g_vec
            has_signal = True

        if not has_signal:
            # Ultimate fallback: Bayesian popularity quality
            return self.bayesian_quality.copy()

        norm = np.linalg.norm(profile_vec)
        if norm < 1e-8:
            return self.bayesian_quality.copy()

        sims = cosine_similarity(profile_vec, self.tfidf_matrix).ravel()
        # Normalize cosine similarity to [0, 1]
        s_min, s_max = float(sims.min()), float(sims.max())
        sims_norm = (sims - s_min) / (s_max - s_min + 1e-8)

        # Blend topical similarity + Bayesian/popularity quality (plus gentle recency for Cold Start)
        if len(valid_rated) == 0:
            recency = getattr(self, "recency_score", np.zeros(n_books, dtype=float))
            final_scores = 0.58 * sims_norm + 0.26 * self.bayesian_quality + 0.16 * recency
        else:
            final_scores = 0.80 * sims_norm + 0.20 * self.bayesian_quality
        return final_scores

    def recommend_for_user(
        self,
        user_ratings: dict[int, float],
        favorite_genres: Optional[list[str]] = None,
        top_n: int = 10,
        exclude_ids: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Return top_n (book_id, score) recommendations based on Content-Based Filtering."""
        scores = self.score_all_for_user(user_ratings, favorite_genres)
        excluded = set(user_ratings.keys()) | (exclude_ids or set())
        for bid in excluded:
            if bid in self.book_id_to_idx:
                scores[self.book_id_to_idx[bid]] = -1.0

        top_indices = np.argpartition(-scores, top_n)[:top_n]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(int(self.book_ids[i]), float(scores[i])) for i in top_indices]

    def predict_ratings_for_user(
        self,
        user_ratings: dict[int, float],
        candidate_book_ids: np.ndarray,
        top_k_neighbors: int = 20,
    ) -> np.ndarray:
        """
        Predict 1-5 star ratings for candidate books using item-based content similarity
        to the user's known ratings (used for RMSE / MAE offline evaluation).
        """
        valid_items = [(self.book_id_to_idx[b], float(r)) for b, r in user_ratings.items() if b in self.book_id_to_idx]
        if not valid_items:
            return np.full(len(candidate_book_ids), self.global_mean, dtype=float)

        rated_indices = np.array([i for i, _ in valid_items], dtype=int)
        rated_scores = np.array([r for _, r in valid_items], dtype=float)
        user_mean = float(rated_scores.mean())
        rated_centered = rated_scores - user_mean

        cand_indices = [self.book_id_to_idx.get(int(b), -1) for b in candidate_book_ids]
        valid_mask = np.array([ci >= 0 for ci in cand_indices], dtype=bool)
        preds = np.full(len(candidate_book_ids), user_mean, dtype=float)

        if not valid_mask.any():
            return preds

        valid_cand_idx = np.array([ci for ci in cand_indices if ci >= 0], dtype=int)
        sim_mat = cosine_similarity(self.tfidf_matrix[valid_cand_idx], self.tfidf_matrix[rated_indices])

        pred_valid = np.empty(len(valid_cand_idx), dtype=float)
        for row_i in range(len(valid_cand_idx)):
            sims = sim_mat[row_i]
            if len(sims) > top_k_neighbors:
                top_k = np.argpartition(-sims, top_k_neighbors)[:top_k_neighbors]
                sims_k = sims[top_k]
                cent_k = rated_centered[top_k]
            else:
                sims_k = sims
                cent_k = rated_centered

            denom = float(np.sum(np.abs(sims_k)))
            book_bias = 0.25 * (self.book_avg_rating[valid_cand_idx[row_i]] - self.global_mean)
            if denom > 1e-6:
                est = user_mean + book_bias + float(np.dot(sims_k, cent_k) / (denom + 0.5))
            else:
                est = user_mean + book_bias
            pred_valid[row_i] = np.clip(est, 1.0, 5.0)

        preds[valid_mask] = pred_valid
        return preds

    def explain_match(self, user_ratings: dict[int, float], target_book_id: int) -> Optional[int]:
        """Return the highest-rated book in the user's history that is most similar to target_book_id."""
        if target_book_id not in self.book_id_to_idx:
            return None
        liked = [bid for bid, r in user_ratings.items() if r >= 4.0 and bid in self.book_id_to_idx]
        if not liked:
            liked = [bid for bid in user_ratings.keys() if bid in self.book_id_to_idx]
        if not liked:
            return None

        t_idx = self.book_id_to_idx[target_book_id]
        l_idx = [self.book_id_to_idx[b] for b in liked]
        sims = cosine_similarity(self.tfidf_matrix[t_idx], self.tfidf_matrix[l_idx]).ravel()
        best_pos = int(np.argmax(sims))
        if sims[best_pos] > 0.08:
            return liked[best_pos]
        return None

    def save(self, path: Optional[Path] = None) -> Path:
        out = path or (MODELS_DIR / "content_based.joblib")
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ContentBasedRecommender":
        src = path or (MODELS_DIR / "content_based.joblib")
        return joblib.load(src)
