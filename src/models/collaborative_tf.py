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

        self.global_mean = float(ratings.mean())
        y_centered = ratings - self.global_mean

        # Shuffle before validation split so validation covers all users/books uniformly
        rng = np.random.default_rng(RANDOM_SEED)
        perm = rng.permutation(len(ratings))
        u_idx, i_idx, y_centered = u_idx[perm], i_idx[perm], y_centered[perm]

        self.model = self._build_model(len(users), len(books))
        print(
            f"[TensorFlow-NCF] Training Neural Collaborative Filtering "
            f"({len(users):,} users, {len(books):,} books, {len(ratings):,} ratings)..."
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
            x=[u_idx, i_idx],
            y=y_centered,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=0.10,
            callbacks=callbacks,
            verbose=verbose,
        )

        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self._extract_item_representations()
        best_val = min(self.history.get("val_rmse", [0.0]))
        print(f"[TensorFlow-NCF] Finished training | Best Val RMSE: {best_val:.4f}")
        return self

    def predict_batch(self, user_ids: np.ndarray, book_ids: np.ndarray) -> np.ndarray:
        """Predict 1-5 ratings for arrays of (user_id, book_id) pairs using the trained Keras network."""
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
            preds[known_mask] = np.clip(raw + self.global_mean, 1.0, 5.0)

        # Fallback for unseen user but known book -> global_mean + book_bias
        book_only = (u_mapped < 0) & (b_mapped >= 0)
        if book_only.any():
            preds[book_only] = np.clip(self.global_mean + self.book_biases[b_mapped[book_only]], 1.0, 5.0)

        return preds

    def predict_all_for_dataset_user(self, dataset_user_id: int) -> dict[int, float]:
        """Score every CF book for a known dataset user via the trained TensorFlow model."""
        ui = self.user_id_to_idx.get(int(dataset_user_id), -1)
        if ui < 0:
            return {}
        n_books = len(self.idx_to_book_id)
        u_arr = np.full(n_books, ui, dtype=np.int32)
        b_arr = np.arange(n_books, dtype=np.int32)
        raw = self.model.predict([u_arr, b_arr], batch_size=4096, verbose=0).ravel()
        clipped = np.clip(raw + self.global_mean, 1.0, 5.0)
        return {int(bid): float(s) for bid, s in zip(self.idx_to_book_id, clipped)}

    def predict_all_for_live_user(self, user_ratings: dict[int, float]) -> dict[int, float]:
        """
        Real-time neural scoring for any live SQLite user using the learned TensorFlow
        book embedding space + learned book biases.
        """
        valid = [(self.book_id_to_idx[b], float(r)) for b, r in user_ratings.items() if b in self.book_id_to_idx]
        if not valid:
            return {}

        # Weighted preference vector in the learned neural book-embedding space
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
            emb_sims = self.book_embeddings_norm @ user_vec  # Cosine sim in neural space [-1, 1]
        else:
            emb_sims = np.zeros(len(self.idx_to_book_id), dtype=np.float32)

        # Combine user baseline + learned book bias + neural embedding affinity
        user_bias_est = (user_mean - self.global_mean) * (len(valid) / (len(valid) + 5.0))
        raw = self.global_mean + user_bias_est + self.book_biases + 0.90 * emb_sims
        clipped = np.clip(raw, 1.0, 5.0)
        return {int(bid): float(s) for bid, s in zip(self.idx_to_book_id, clipped)}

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
