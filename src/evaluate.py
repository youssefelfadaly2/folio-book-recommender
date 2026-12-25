"""
Offline Model Evaluation & Thesis Chart Generation (Chapter 4 Results).

Evaluates 5 models on the held-out 20% test set:
1. Popularity Baseline (Non-personalized Bayesian average)
2. Content-Based Filtering (Scikit-learn TF-IDF + Cosine Similarity)
3. Collaborative Filtering (Scikit-learn TruncatedSVD)
4. Neural Collaborative Filtering (TensorFlow / Keras NCF)
5. Hybrid AI Recommender (Content + SVD + TensorFlow NCF)

Metrics computed:
- Rating Prediction Accuracy: RMSE, MAE (lower is better)
- Top-10 Ranking Accuracy: Precision@10, Recall@10, NDCG@10 (higher is better)
- Beyond-Accuracy Metrics: Catalog Coverage (%) & Genre Diversity (Unique Genres in Top-10)

Outputs:
- reports/evaluation_results.json
- reports/figures/02_tf_training_curve.png
- reports/figures/03_accuracy_comparison.png
- reports/figures/04_ranking_metrics_comparison.png
- reports/figures/05_coverage_and_diversity.png
"""

import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    RELEVANT_RATING_THRESHOLD,
    EVAL_TOP_K,
    EVAL_MAX_USERS,
    RANDOM_SEED,
)
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _ndcg_at_k(ranked_items: list[int], relevant_set: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(ranked_items[:k], start=1):
        if item in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate_all_models(
    books_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    content_model: ContentBasedRecommender,
    svd_model: SVDCollaborativeRecommender,
    tf_model: NeuralCollaborativeRecommender,
) -> dict:
    """Compute RMSE, MAE, Precision@10, Recall@10, NDCG@10, Coverage, and Genre Diversity."""
    print("\n=== Running Comprehensive Offline Evaluation ===")
    rng = np.random.default_rng(RANDOM_SEED)

    # ------------------------------------------------------------------
    # 1. Rating Prediction Accuracy (RMSE & MAE on full test set)
    # ------------------------------------------------------------------
    y_true = test_df["rating"].values.astype(float)
    test_users = test_df["user_id"].values
    test_books = test_df["book_id"].values

    # Popularity baseline: regularized book mean rating from training set
    global_mean = float(train_df["rating"].mean())
    book_stats = train_df.groupby("book_id")["rating"].agg(["sum", "count"])
    book_bayes_pred = (book_stats["sum"] + 10.0 * global_mean) / (book_stats["count"] + 10.0)
    book_bayes_map = book_bayes_pred.to_dict()
    pred_pop = np.array([book_bayes_map.get(int(b), global_mean) for b in test_books], dtype=float)

    # Scikit-learn SVD predictions
    print("  -> Predicting test ratings with Scikit-learn SVD...")
    pred_svd = svd_model.predict_batch(test_users, test_books).astype(float)

    # TensorFlow NCF predictions
    print("  -> Predicting test ratings with TensorFlow NCF...")
    pred_tf = tf_model.predict_batch(test_users, test_books).astype(float)

    # Build train history lookup per user for Content-Based & Ranking evaluation
    train_by_user: dict[int, dict[int, float]] = {}
    for uid, grp in train_df.groupby("user_id", sort=False):
        train_by_user[int(uid)] = dict(zip(grp["book_id"].astype(int), grp["rating"].astype(float)))

    # Content-Based rating predictions (evaluate across test users grouped for vectorized speed)
    print("  -> Predicting test ratings with Content-Based TF-IDF...")
    pred_cb = np.empty(len(test_df), dtype=float)
    for uid, grp in test_df.groupby("user_id", sort=False):
        u_hist = train_by_user.get(int(uid), {})
        pred_cb[grp.index.values] = content_model.predict_ratings_for_user(
            u_hist, grp["book_id"].values
        )

    # Hybrid rating prediction (consistent active-user blend: 45% Content + 35% TensorFlow NCF + 20% SVD)
    pred_hybrid = np.clip(0.45 * pred_cb + 0.35 * pred_tf + 0.20 * pred_svd, 1.0, 5.0)

    pred_map = {
        "Popularity Baseline": pred_pop,
        "Content-Based (TF-IDF)": pred_cb,
        "Collaborative (Sklearn SVD)": pred_svd,
        "Neural CF (TensorFlow)": pred_tf,
        "Hybrid AI System": pred_hybrid,
    }

    accuracy_results = {}
    for name, preds in pred_map.items():
        accuracy_results[name] = {
            "rmse": round(_rmse(y_true, preds), 4),
            "mae": round(_mae(y_true, preds), 4),
        }
        print(f"     {name:28s} | RMSE: {accuracy_results[name]['rmse']:.4f} | MAE: {accuracy_results[name]['mae']:.4f}")

    # ------------------------------------------------------------------
    # 2. Top-K Ranking Metrics (Precision@10, Recall@10, NDCG@10)
    #    Standard academic protocol (sampled candidate pool of 100 unseen items
    #    containing all test items + random unrated negatives per user)
    # ------------------------------------------------------------------
    print(f"  -> Computing Top-{EVAL_TOP_K} Ranking, Coverage & Diversity across {EVAL_MAX_USERS} test users...")
    cf_book_pool = np.array(sorted(svd_model.book_id_to_idx.keys()), dtype=int)
    book_primary_genre = dict(zip(books_df["book_id"].astype(int), books_df["primary_genre"]))

    test_by_user: dict[int, pd.DataFrame] = {
        int(uid): grp for uid, grp in test_df.groupby("user_id", sort=False)
    }
    eligible_users = [
        uid for uid, grp in test_by_user.items()
        if int((grp["rating"] >= RELEVANT_RATING_THRESHOLD).sum()) >= 3
    ]
    if len(eligible_users) > EVAL_MAX_USERS:
        sampled_users = rng.choice(eligible_users, size=EVAL_MAX_USERS, replace=False)
    else:
        sampled_users = np.array(eligible_users, dtype=int)

    model_names = list(pred_map.keys())
    precision_scores = {m: [] for m in model_names}
    recall_scores = {m: [] for m in model_names}
    ndcg_scores = {m: [] for m in model_names}
    recommended_catalog = {m: set() for m in model_names}
    genre_diversity_scores = {m: [] for m in model_names}

    # Precompute Popularity rank order across cf_book_pool
    pop_scores_pool = np.array([book_bayes_map.get(int(b), global_mean) for b in cf_book_pool], dtype=float)

    for uid in sampled_users:
        uid = int(uid)
        u_train = train_by_user.get(uid, {})
        u_test_grp = test_by_user[uid]
        relevant_items = set(
            u_test_grp[u_test_grp["rating"] >= RELEVANT_RATING_THRESHOLD]["book_id"].astype(int).values
        )
        test_items = set(u_test_grp["book_id"].astype(int).values)
        seen_or_test = set(u_train.keys()) | test_items

        # Build 100-item candidate evaluation set: all test items + random unseen negatives
        n_neg = max(20, 100 - len(test_items))
        neg_candidates = [b for b in rng.choice(cf_book_pool, size=n_neg * 2, replace=False) if int(b) not in seen_or_test][:n_neg]
        candidates = np.array(list(test_items) + [int(b) for b in neg_candidates], dtype=int)
        u_arr = np.full(len(candidates), uid, dtype=int)

        # Score candidates with each of the 5 models
        sc_pop = np.array([book_bayes_map.get(int(b), global_mean) for b in candidates], dtype=float)
        cb_all = content_model.score_all_for_user(u_train)
        sc_cb = np.array([cb_all[content_model.book_id_to_idx[int(b)]] for b in candidates], dtype=float)
        sc_svd = svd_model.predict_batch(u_arr, candidates).astype(float)
        sc_tf = tf_model.predict_batch(u_arr, candidates).astype(float)

        # Normalize scores to [0, 1] for hybrid ranking fusion
        def _n01(x):
            lo, hi = x.min(), x.max()
            return (x - lo) / (hi - lo + 1e-8)

        sc_hybrid = 0.45 * _n01(sc_cb) + 0.35 * _n01(sc_tf) + 0.20 * _n01(sc_svd)

        cand_score_dict = {
            "Popularity Baseline": sc_pop,
            "Content-Based (TF-IDF)": sc_cb,
            "Collaborative (Sklearn SVD)": sc_svd,
            "Neural CF (TensorFlow)": sc_tf,
            "Hybrid AI System": sc_hybrid,
        }

        for m, sc in cand_score_dict.items():
            top_idx = np.argsort(-sc)[:EVAL_TOP_K]
            top_books = [int(candidates[i]) for i in top_idx]
            hits = sum(1 for b in top_books if b in relevant_items)
            precision_scores[m].append(hits / EVAL_TOP_K)
            recall_scores[m].append(hits / len(relevant_items))
            ndcg_scores[m].append(_ndcg_at_k(top_books, relevant_items, EVAL_TOP_K))
            recommended_catalog[m].update(top_books)
            unique_genres = len({book_primary_genre.get(b, "Other") for b in top_books})
            genre_diversity_scores[m].append(unique_genres)

    total_cf_books = len(cf_book_pool)
    final_metrics = {}
    for m in model_names:
        final_metrics[m] = {
            "rmse": accuracy_results[m]["rmse"],
            "mae": accuracy_results[m]["mae"],
            "precision_at_10": round(float(np.mean(precision_scores[m])), 4),
            "recall_at_10": round(float(np.mean(recall_scores[m])), 4),
            "ndcg_at_10": round(float(np.mean(ndcg_scores[m])), 4),
            "catalog_coverage_pct": round(len(recommended_catalog[m]) / total_cf_books * 100.0, 2),
            "avg_unique_genres_top10": round(float(np.mean(genre_diversity_scores[m])), 2),
        }

    results = {
        "evaluation_protocol": {
            "test_ratings_evaluated": int(len(test_df)),
            "ranking_users_sampled": int(len(sampled_users)),
            "top_k": EVAL_TOP_K,
            "relevant_threshold": RELEVANT_RATING_THRESHOLD,
            "candidate_pool_size": 100,
        },
        "models": final_metrics,
        "tf_training_history": tf_model.history,
    }

    out_json = REPORTS_DIR / "evaluation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  -> Saved evaluation metrics to {out_json}")

    generate_evaluation_charts(results)
    return results


def generate_evaluation_charts(results: dict) -> None:
    """Generate publication-quality Chapter 4 figures saved to reports/figures/."""
    sns.set_theme(style="whitegrid")
    models = list(results["models"].keys())
    short_labels = ["Popularity\nBaseline", "Content-Based\n(TF-IDF)", "Collaborative\n(Sklearn SVD)", "Neural CF\n(TensorFlow)", "Hybrid AI\nSystem"]
    palette = ["#94A3B8", "#0EA5E9", "#10B981", "#0F172A", "#2563EB"]

    # ------------------------------------------------------------------
    # Figure 2: TensorFlow NCF Training & Validation Curve
    # ------------------------------------------------------------------
    hist = results.get("tf_training_history", {})
    if hist and "rmse" in hist and "val_rmse" in hist:
        epochs = range(1, len(hist["rmse"]) + 1)
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=180)
        ax.plot(epochs, hist["rmse"], marker="o", linewidth=2.3, color="#0F172A", label="Training RMSE")
        ax.plot(epochs, hist["val_rmse"], marker="s", linewidth=2.3, color="#2563EB", label="Validation RMSE")
        ax.set_title("TensorFlow Neural Collaborative Filtering — Learning Curve", fontsize=13, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Training Epoch", fontsize=11)
        ax.set_ylabel("Root Mean Squared Error (RMSE)", fontsize=11)
        ax.set_xticks(list(epochs))
        ax.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "02_tf_training_curve.png", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Prediction Error Comparison (RMSE & MAE — Lower is Better)
    # ------------------------------------------------------------------
    rmses = [results["models"][m]["rmse"] for m in models]
    maes = [results["models"][m]["mae"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    b1 = axes[0].bar(short_labels, rmses, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[0].set_title("Rating Prediction Error — RMSE (Lower is Better)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[0].set_ylabel("RMSE", fontsize=11)
    axes[0].set_ylim(0, max(rmses) * 1.18)
    for bar, val in zip(b1, rmses):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    b2 = axes[1].bar(short_labels, maes, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[1].set_title("Rating Prediction Error — MAE (Lower is Better)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[1].set_ylabel("MAE", fontsize=11)
    axes[1].set_ylim(0, max(maes) * 1.18)
    for bar, val in zip(b2, maes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Top-10 Ranking Metrics (Precision@10, Recall@10, NDCG@10)
    # ------------------------------------------------------------------
    x = np.arange(len(models))
    width = 0.25
    p10 = [results["models"][m]["precision_at_10"] for m in models]
    r10 = [results["models"][m]["recall_at_10"] for m in models]
    n10 = [results["models"][m]["ndcg_at_10"] for m in models]

    fig, ax = plt.subplots(figsize=(11, 5), dpi=180)
    rects1 = ax.bar(x - width, p10, width, label="Precision@10", color="#0F172A", edgecolor="#0F172A", linewidth=0.7)
    rects2 = ax.bar(x, r10, width, label="Recall@10", color="#0EA5E9", edgecolor="#0F172A", linewidth=0.7)
    rects3 = ax.bar(x + width, n10, width, label="NDCG@10", color="#2563EB", edgecolor="#0F172A", linewidth=0.7)

    ax.set_title("Top-10 Recommendation Ranking Quality (Higher is Better)", fontsize=13, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, min(1.08, max(p10 + r10 + n10) * 1.22))
    ax.legend(frameon=True)

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_ranking_metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Beyond-Accuracy — Catalog Coverage & Genre Diversity
    # ------------------------------------------------------------------
    cov = [results["models"][m]["catalog_coverage_pct"] for m in models]
    div = [results["models"][m]["avg_unique_genres_top10"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    b3 = axes[0].bar(short_labels, cov, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[0].set_title("Catalog Coverage (% of Books Recommended)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[0].set_ylabel("Coverage (%)", fontsize=11)
    axes[0].set_ylim(0, max(cov) * 1.18 + 2)
    for bar, val in zip(b3, cov):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    b4 = axes[1].bar(short_labels, div, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[1].set_title("Average Unique Genres per Top-10 List", fontsize=12, fontweight="bold", color="#0F172A")
    axes[1].set_ylabel("Unique Genres", fontsize=11)
    axes[1].set_ylim(0, max(div) * 1.25 + 0.5)
    for bar, val in zip(b4, div):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_coverage_and_diversity.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved 4 evaluation figures into {FIGURES_DIR}")


if __name__ == "__main__":
    books_df = pd.read_csv(PROCESSED_DATA_DIR / "books_clean.csv")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_ratings.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_ratings.csv")

    cb = ContentBasedRecommender.load()
    svd = SVDCollaborativeRecommender.load()
    tf_ncf = NeuralCollaborativeRecommender.load()

    evaluate_all_models(books_df, train_df, test_df, cb, svd, tf_ncf)
