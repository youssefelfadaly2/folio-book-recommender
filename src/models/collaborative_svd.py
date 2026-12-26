"""
Collaborative Filtering Model — Scikit-learn TruncatedSVD Matrix Factorization.

How it works:
1. Computes global rating mean (mu), regularized user biases (b_u), and regularized
   item biases (b_i) from the training interactions.
2. Centers observed ratings around the baseline (r - mu - b_u - b_i) into a sparse
   user-item matrix and extracts K latent factors using Scikit-learn's TruncatedSVD.
3. For known dataset users: predicts ratings via baseline + U_u · V_i.
4. For brand-new live users in the web app: projects their SQLite ratings directly
   into the learned latent space using Ridge Regression (instant online folding-in
   in < 1ms without retraining the model!).
"""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from src.config import MODELS_DIR, SVD_N_COMPONENTS, SVD_RIDGE_LAMBDA, RANDOM_SEED


class SVDCollaborativeRecommender:
    """Matrix Factorization Collaborative Filtering using Scikit-learn TruncatedSVD."""

    def __init__(self, n_components: int = SVD_N_COMPONENTS, ridge_lambda: float = SVD_RIDGE_LAMBDA):
        self.n_components = n_components
        self.ridge_lambda = ridge_lambda

        self.global_mean: float = 4.0
        self.user_id_to_idx: dict[int, int] = {}
        self.book_id_to_idx: dict[int, int] = {}
        self.idx_to_book_id: np.ndarray = np.array([], dtype=int)

        self.user_bias: np.ndarray = np.array([], dtype=np.float32)
        self.item_bias: np.ndarray = np.array([], dtype=np.float32)
        self.user_factors: np.ndarray = np.array([], dtype=np.float32)  # (n_users, k) = U * S
        self.item_factors: np.ndarray = np.array([], dtype=np.float32)  # (n_items, k) = V

    def fit(self, train_df: pd.DataFrame) -> "SVDCollaborativeRecommender":
        """Fit baseline biases + TruncatedSVD latent factors on training ratings."""
        users = np.sort(train_df["user_id"].unique())
        books = np.sort(train_df["book_id"].unique())
        self.user_id_to_idx = {int(u): i for i, u in enumerate(users)}
        self.book_id_to_idx = {int(b): i for i, b in enumerate(books)}
        self.idx_to_book_id = books.astype(int)

        u_idx = train_df["user_id"].map(self.user_id_to_idx).values
        i_idx = train_df["book_id"].map(self.book_id_to_idx).values
        ratings = train_df["rating"].astype(np.float32).values

        n_users = len(users)
        n_items = len(books)
        self.global_mean = float(ratings.mean())

        # Compute regularized item biases first, then regularized user biases
        reg_i, reg_u = 10.0, 10.0
        item_sum = np.bincount(i_idx, weights=(ratings - self.global_mean), minlength=n_items)
        item_cnt = np.bincount(i_idx, minlength=n_items)
        self.item_bias = (item_sum / (item_cnt + reg_i)).astype(np.float32)

        residuals_after_item = ratings - self.global_mean - self.item_bias[i_idx]
        user_sum = np.bincount(u_idx, weights=residuals_after_item, minlength=n_users)
        user_cnt = np.bincount(u_idx, minlength=n_users)
        self.user_bias = (user_sum / (user_cnt + reg_u)).astype(np.float32)

        # Residual interaction matrix centered around (mu + b_u + b_i)
        residuals = ratings - (self.global_mean + self.user_bias[u_idx] + self.item_bias[i_idx])
        sparse_mat = csr_matrix((residuals, (u_idx, i_idx)), shape=(n_users, n_items), dtype=np.float32)

        k = min(self.n_components, min(n_users, n_items) - 1)
        svd = TruncatedSVD(n_components=k, n_iter=7, random_state=RANDOM_SEED)
        # user_factors = U * S (n_users, k), item_factors = V (n_items, k)
        self.user_factors = svd.fit_transform(sparse_mat).astype(np.float32)
        self.item_factors = svd.components_.T.astype(np.float32)

        explained = float(svd.explained_variance_ratio_.sum()) * 100.0
        print(
            f"[SVD-CF] Fitted TruncatedSVD (k={k}) on {len(train_df):,} ratings "
            f"({n_users:,} users x {n_items:,} books) | Explained variance: {explained:.1f}%"
        )
        return self

    def predict_batch(self, user_ids: np.ndarray, book_ids: np.ndarray, clip: bool = True) -> np.ndarray:
        """Predict ratings for arrays of (user_id, book_id) pairs (clip=True for RMSE, clip=False for raw ranking)."""
        u_idx = np.array([self.user_id_to_idx.get(int(u), -1) for u in user_ids], dtype=np.int32)
        i_idx = np.array([self.book_id_to_idx.get(int(b), -1) for b in book_ids], dtype=np.int32)

        preds = np.full(len(user_ids), self.global_mean, dtype=np.float32)
        u_valid = u_idx >= 0
        i_valid = i_idx >= 0
        both = u_valid & i_valid

        if u_valid.any():
            preds[u_valid] += self.user_bias[u_idx[u_valid]]
        if i_valid.any():
            preds[i_valid] += self.item_bias[i_idx[i_valid]]
        if both.any():
            preds[both] += np.sum(
                self.user_factors[u_idx[both]] * self.item_factors[i_idx[both]], axis=1
            )
        return np.clip(preds, 1.0, 5.0) if clip else preds

    def predict_all_for_dataset_user(self, dataset_user_id: int, clip: bool = True) -> dict[int, float]:
        """Predict ratings across all CF books for a known dataset user."""
        ui = self.user_id_to_idx.get(int(dataset_user_id), -1)
        if ui < 0:
            return {}
        raw = self.global_mean + self.user_bias[ui] + self.item_bias + (self.item_factors @ self.user_factors[ui])
        out = np.clip(raw, 1.0, 5.0) if clip else raw
        return {int(bid): float(s) for bid, s in zip(self.idx_to_book_id, out)}

    def predict_all_for_live_user(self, user_ratings: dict[int, float], clip: bool = True) -> dict[int, float]:
        """
        Real-time online folding-in for ANY user (including newly registered SQLite users):
        Computes user bias + Ridge-regularized latent vector from their live ratings.
        Pass clip=False for tie-free ranking and clip=True for [1, 5] display estimates.
        """
        valid = [(self.book_id_to_idx[b], float(r)) for b, r in user_ratings.items() if b in self.book_id_to_idx]
        if not valid:
            return {}

        idx_obs = np.array([i for i, _ in valid], dtype=int)
        r_obs = np.array([r for _, r in valid], dtype=float)

        # Estimate regularized user bias
        b_u = float(np.sum(r_obs - self.global_mean - self.item_bias[idx_obs]) / (len(valid) + 10.0))
        residuals = r_obs - (self.global_mean + b_u + self.item_bias[idx_obs])

        # Ridge projection: u_new = (V_O^T V_O + lambda * I)^-1 V_O^T residuals
        V_obs = self.item_factors[idx_obs]  # (m, k)
        k = self.item_factors.shape[1]
        A = (V_obs.T @ V_obs) + self.ridge_lambda * np.eye(k, dtype=np.float32)
        rhs = V_obs.T @ residuals.astype(np.float32)
        u_vec = np.linalg.solve(A, rhs)

        confidence = min(1.0, len(valid) / 5.0)
        raw = self.global_mean + b_u + self.item_bias + confidence * (self.item_factors @ u_vec)
        out = np.clip(raw, 1.0, 5.0) if clip else raw
        return {int(bid): float(s) for bid, s in zip(self.idx_to_book_id, out)}

    def recommend_for_user(
        self,
        user_ratings: dict[int, float],
        dataset_user_id: Optional[int] = None,
        top_n: int = 10,
        exclude_ids: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Return top_n (book_id, predicted_rating) recommendations."""
        if user_ratings:
            pred_map = self.predict_all_for_live_user(user_ratings)
        elif dataset_user_id is not None:
            pred_map = self.predict_all_for_dataset_user(dataset_user_id)
        else:
            return []

        excluded = set(user_ratings.keys()) | (exclude_ids or set())
        filtered = [(bid, sc) for bid, sc in pred_map.items() if bid not in excluded]
        filtered.sort(key=lambda x: x[1], reverse=True)
        return filtered[:top_n]

    def save(self, path: Optional[Path] = None) -> Path:
        out = path or (MODELS_DIR / "collaborative_svd.joblib")
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "SVDCollaborativeRecommender":
        src = path or (MODELS_DIR / "collaborative_svd.joblib")
        return joblib.load(src)
