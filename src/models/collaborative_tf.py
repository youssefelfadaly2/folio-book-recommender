"""
Neural Collaborative Filtering (NCF) Model built with TensorFlow / Keras.

Architecture (inspired by He et al., 2017 — NeuMF):
- GMF Branch (Generalized Matrix Factorization):
    Element-wise product of learned User Embedding and Book Embedding
    capturing linear latent interactions.
- MLP Branch (Multi-Layer Perceptron):
    Concatenated User + Book Embeddings passed through Dense(64, ReLU) -> Dropout
    -> Dense(32, ReLU) -> Dropout to learn non-linear preference patterns.
- Bias Terms:
    Learned User Bias + Book Bias added to the fused output.
- Training Target:
    Mean-centered rating (r - global_mean) with MSE loss + Adam optimizer + EarlyStopping.
- Live User Support:
    Extracts L2-normalized learned Book Embeddings + Book Biases so brand-new SQLite
    users get instant neural embedding recommendations in real time without retraining!
"""

import json
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.config import (
    MODELS_DIR,
    TF_EMBEDDING_DIM,
    TF_EPOCHS,
    TF_BATCH_SIZE,
    TF_LEARNING_RATE,
    RANDOM_SEED,
)


class NeuralCollaborativeRecommender:
    """TensorFlow/Keras Neural Collaborative Filtering (GMF + MLP) recommender."""

    def __init__(
        self,
        embedding_dim: int = TF_EMBEDDING_DIM,
        epochs: int = TF_EPOCHS,
        batch_size: int = TF_BATCH_SIZE,
        learning_rate: float = TF_LEARNING_RATE,
    ):
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        self.global_mean: float = 4.0
        self.user_id_to_idx: dict[int, int] = {}
        self.book_id_to_idx: dict[int, int] = {}
        self.idx_to_book_id: np.ndarray = np.array([], dtype=int)

        self.model: Optional[keras.Model] = None
        self.book_embeddings_norm: np.ndarray = np.array([], dtype=np.float32)
        self.book_biases: np.ndarray = np.array([], dtype=np.float32)
        self.history: dict[str, list[float]] = {}

    def _build_model(self, n_users: int, n_books: int) -> keras.Model:
        """Build a clean Keras Functional API Neural Collaborative Filtering model."""
        reg = regularizers.l2(1e-5)

        user_input = layers.Input(shape=(1,), dtype="int32", name="user_input")
        book_input = layers.Input(shape=(1,), dtype="int32", name="book_input")

        # GMF branch embeddings
        user_gmf = layers.Flatten()(
            layers.Embedding(n_users, self.embedding_dim, embeddings_regularizer=reg, name="user_gmf_emb")(user_input)
        )
        book_gmf = layers.Flatten()(
            layers.Embedding(n_books, self.embedding_dim, embeddings_regularizer=reg, name="book_gmf_emb")(book_input)
        )
        gmf_product = layers.Multiply(name="gmf_multiply")([user_gmf, book_gmf])

        # MLP branch embeddings
        user_mlp = layers.Flatten()(
            layers.Embedding(n_users, self.embedding_dim, embeddings_regularizer=reg, name="user_mlp_emb")(user_input)
        )
        book_mlp = layers.Flatten()(
            layers.Embedding(n_books, self.embedding_dim, embeddings_regularizer=reg, name="book_mlp_emb")(book_input)
        )
        mlp_vec = layers.Concatenate(name="mlp_concat")([user_mlp, book_mlp])
        mlp_vec = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="mlp_dense_1")(mlp_vec)
        mlp_vec = layers.Dropout(0.25, name="mlp_dropout_1")(mlp_vec)
        mlp_vec = layers.Dense(32, activation="relu", kernel_regularizer=reg, name="mlp_dense_2")(mlp_vec)
        mlp_vec = layers.Dropout(0.15, name="mlp_dropout_2")(mlp_vec)

        # Fuse GMF + MLP
        fusion = layers.Concatenate(name="neu_mf_fusion")([gmf_product, mlp_vec])
        interaction_out = layers.Dense(1, name="interaction_score")(fusion)

        # Learned User & Book bias scalars
        user_bias = layers.Flatten()(
            layers.Embedding(n_users, 1, embeddings_initializer="zeros", embeddings_regularizer=reg, name="user_bias")(user_input)
        )
        book_bias = layers.Flatten()(
            layers.Embedding(n_books, 1, embeddings_initializer="zeros", embeddings_regularizer=reg, name="book_bias")(book_input)
        )

        # Predicted centered rating: (r - global_mean)
        output = layers.Add(name="predicted_centered_rating")([interaction_out, user_bias, book_bias])

        model = keras.Model(inputs=[user_input, book_input], outputs=output, name="NeuralCollaborativeFiltering")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse",
            metrics=[keras.metrics.RootMeanSquaredError(name="rmse"), keras.metrics.MeanAbsoluteError(name="mae")],
        )
        return model

    def _extract_item_representations(self) -> None:
        """Extract normalized combined book embeddings & biases for instant live-user inference."""
        gmf_emb = self.model.get_layer("book_gmf_emb").get_weights()[0]
        mlp_emb = self.model.get_layer("book_mlp_emb").get_weights()[0]
        combined = np.concatenate([gmf_emb, mlp_emb], axis=1).astype(np.float32)
        norms = np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8
        self.book_embeddings_norm = combined / norms
        self.book_biases = self.model.get_layer("book_bias").get_weights()[0].ravel().astype(np.float32)

    def fit(self, train_df: pd.DataFrame, verbose: int = 1) -> "NeuralCollaborativeRecommender":
        """Train the TensorFlow NCF model on training ratings with validation early stopping."""
        tf.keras.utils.set_random_seed(RANDOM_SEED)

        users = np.sort(train_df["user_id"].unique())
        books = np.sort(train_df["book_id"].unique())
        self.user_id_to_idx = {int(u): i for i, u in enumerate(users)}
        self.book_id_to_idx = {int(b): i for i, b in enumerate(books)}
        self.idx_to_book_id = books.astype(int)

        u_idx = train_df["user_id"].map(self.user_id_to_idx).values.astype(np.int32)
        i_idx = train_df["book_id"].map(self.book_id_to_idx).values.astype(np.int32)
        ratings = train_df["rating"].values.astype(np.float32)

        # Split 90% train / 10% validation FIRST before computing global_mean (strict validation isolation)
        rng = np.random.default_rng(RANDOM_SEED)
        perm = rng.permutation(len(ratings))
        u_idx, i_idx, ratings = u_idx[perm], i_idx[perm], ratings[perm]

        split_idx = int(len(ratings) * 0.90)
        u_tr, i_tr, r_tr = u_idx[:split_idx], i_idx[:split_idx], ratings[:split_idx]
        u_val, i_val, r_val = u_idx[split_idx:], i_idx[split_idx:], ratings[split_idx:]

        self.global_mean = float(r_tr.mean())
        y_tr = r_tr - self.global_mean
        y_val = r_val - self.global_mean

        self.model = self._build_model(len(users), len(books))
        print(
            f"[TensorFlow-NCF] Training Neural Collaborative Filtering "
            f"({len(users):,} users, {len(books):,} books, {len(r_tr):,} train / {len(r_val):,} val ratings)..."
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_rmse",
                patience=2,
                restore_best_weights=True,
                mode="min",
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_rmse",
                factor=0.5,
                patience=1,
                min_lr=1e-4,
                mode="min",
            ),
        ]

        hist = self.model.fit(
            x=[u_tr, i_tr],
            y=y_tr,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_data=([u_val, i_val], y_val),
            callbacks=callbacks,
            verbose=verbose,
        )

        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self._extract_item_representations()
        best_val = min(self.history.get("val_rmse", [0.0]))
        print(f"[TensorFlow-NCF] Finished training | Best Val RMSE: {best_val:.4f}")
        return self

    def predict_batch(self, user_ids: np.ndarray, book_ids: np.ndarray, clip: bool = True) -> np.ndarray:
        """Predict ratings for arrays of (user_id, book_id) pairs (clip=True for RMSE, clip=False for raw ranking)."""
        n = len(user_ids)
        preds = np.full(n, self.global_mean, dtype=np.float32)

        u_mapped = np.array([self.user_id_to_idx.get(int(u), -1) for u in user_ids], dtype=np.int32)
        b_mapped = np.array([self.book_id_to_idx.get(int(b), -1) for b in book_ids], dtype=np.int32)
        known_mask = (u_mapped >= 0) & (b_mapped >= 0)

        if known_mask.any():
            raw = self.model.predict(
                [u_mapped[known_mask], b_mapped[known_mask]],
                batch_size=4096,
                verbose=0,
            ).ravel()
            vals = raw + self.global_mean
            preds[known_mask] = np.clip(vals, 1.0, 5.0) if clip else vals

        # Fallback for unseen user but known book -> global_mean + book_bias
        book_only = (u_mapped < 0) & (b_mapped >= 0)
        if book_only.any():
            vals_b = self.global_mean + self.book_biases[b_mapped[book_only]]
            preds[book_only] = np.clip(vals_b, 1.0, 5.0) if clip else vals_b

        return preds

    def predict_all_for_dataset_user(self, dataset_user_id: int, clip: bool = True) -> dict[int, float]:
        """Score every CF book for a known dataset user via the trained TensorFlow model."""
        ui = self.user_id_to_idx.get(int(dataset_user_id), -1)
        if ui < 0:
            return {}
        n_books = len(self.idx_to_book_id)
        u_arr = np.full(n_books, ui, dtype=np.int32)
        b_arr = np.arange(n_books, dtype=np.int32)
        raw = self.model.predict([u_arr, b_arr], batch_size=4096, verbose=0).ravel() + self.global_mean
        out = np.clip(raw, 1.0, 5.0) if clip else raw
        return {int(bid): float(s) for bid, s in zip(self.idx_to_book_id, out)}

    def predict_all_for_live_user(self, user_ratings: dict[int, float], clip: bool = True) -> dict[int, float]:
        """
        Real-time neural scoring for any live SQLite user using the learned TensorFlow
        book embedding space + learned book biases.
        Pass clip=False for tie-free ranking and clip=True for [1, 5] display estimates.
        """
        valid = [(self.book_id_to_idx[b], float(r)) for b, r in user_ratings.items() if b in self.book_id_to_idx]
        if not valid:
            return {}

        emb_dim = self.book_embeddings_norm.shape[1]
        user_vec = np.zeros(emb_dim, dtype=np.float32)
        user_mean = float(np.mean([r for _, r in valid]))

        for idx, r in valid:
            weight = r - 2.8
            if abs(weight) < 0.05:
                weight = 0.2
            user_vec += weight * self.book_embeddings_norm[idx]

        norm = float(np.linalg.norm(user_vec))
        if norm > 1e-8:
            user_vec /= norm
            emb_sims = self.book_embeddings_norm @ user_vec
        else:
            emb_sims = np.zeros(len(self.idx_to_book_id), dtype=np.float32)

        user_bias_est = (user_mean - self.global_mean) * (len(valid) / (len(valid) + 5.0))
        raw = self.global_mean + user_bias_est + self.book_biases + 0.90 * emb_sims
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

    def save(self, models_dir: Optional[Path] = None) -> Path:
        out_dir = models_dir or MODELS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        keras_path = out_dir / "ncf_model.keras"
        meta_path = out_dir / "ncf_meta.joblib"
        hist_path = out_dir / "ncf_history.json"

        self.model.save(keras_path)
        meta = {
            "embedding_dim": self.embedding_dim,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "global_mean": self.global_mean,
            "user_id_to_idx": self.user_id_to_idx,
            "book_id_to_idx": self.book_id_to_idx,
            "idx_to_book_id": self.idx_to_book_id,
            "book_embeddings_norm": self.book_embeddings_norm,
            "book_biases": self.book_biases,
            "history": self.history,
        }
        joblib.dump(meta, meta_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        return keras_path

    @classmethod
    def load(cls, models_dir: Optional[Path] = None) -> "NeuralCollaborativeRecommender":
        src_dir = models_dir or MODELS_DIR
        meta = joblib.load(src_dir / "ncf_meta.joblib")
        obj = cls(
            embedding_dim=meta["embedding_dim"],
            epochs=meta["epochs"],
            batch_size=meta["batch_size"],
            learning_rate=meta["learning_rate"],
        )
        obj.global_mean = meta["global_mean"]
        obj.user_id_to_idx = meta["user_id_to_idx"]
        obj.book_id_to_idx = meta["book_id_to_idx"]
        obj.idx_to_book_id = meta["idx_to_book_id"]
        obj.book_embeddings_norm = meta["book_embeddings_norm"]
        obj.book_biases = meta["book_biases"]
        obj.history = meta["history"]
        obj.model = keras.models.load_model(src_dir / "ncf_model.keras")
        return obj
