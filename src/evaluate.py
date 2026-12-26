"""
Unified Leak-Free Offline Evaluation & Thesis Chart Generation.

Guarantees scientific consistency across all thesis tables and figures:
1. Rating Prediction (RMSE & MAE on all held-out test ratings):
   - Regularized Item Mean (Popularity Baseline)
   - User + Item Biases (non-latent additive control baseline)
   - Content-Based (TF-IDF with train-only rating priors)
   - Collaborative Filtering (Scikit-learn TruncatedSVD)
   - Neural Collaborative Filtering (TensorFlow / Keras GMF + MLP)
   - Hybrid AI System (45% Content + 35% Neural CF + 20% SVD)
2. Primary Ranking Evaluation — Full CF Pool (all unseen titles from the 1,385-book CF catalog):
   - Uses clipped [1, 5] predictions for RMSE/MAE rating error, and unclipped raw scores
     with deterministic book_id tie-breaks for Top-K ranking (matching live serving).
   - Computes Precision@K, Recall@K, NDCG@K, Catalog Reach, and Unique Primary Genres
     for K = 3, 5, 10, 20 from ONE single ranking per reader (zero cross-table drift).
   - Separately reports Known-User Offline CF and an Offline Simulation of Warm Profiles
     without User-ID lookup (distinct from brand-new user generalization).
3. Saves unified metrics to reports/evaluation_results.json and charts 02..06.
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

K_VALUES = [3, 5, 10, 20]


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


def _n01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def evaluate_all_models(
    books_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    content_model: ContentBasedRecommender,
    svd_model: SVDCollaborativeRecommender,
    tf_model: NeuralCollaborativeRecommender,
) -> dict:
    """Run unified leak-free rating prediction and full-pool Top-K ranking evaluation."""
    print("\n=== Running Unified Leak-Free Offline Evaluation ===")
    rng = np.random.default_rng(RANDOM_SEED)

    # ------------------------------------------------------------------
    # 1. Rating Prediction Accuracy (RMSE & MAE on full test set)
    # ------------------------------------------------------------------
    y_true = test_df["rating"].values.astype(float)
    test_users = test_df["user_id"].values
    test_books = test_df["book_id"].values

    # Regularized Item Mean (Popularity Baseline — train-only)
    global_mean = float(train_df["rating"].mean())
    book_stats = train_df.groupby("book_id")["rating"].agg(["sum", "count"])
    book_bayes_pred = (book_stats["sum"] + 10.0 * global_mean) / (book_stats["count"] + 10.0)
    book_bayes_map = book_bayes_pred.to_dict()
    pred_pop = np.array([book_bayes_map.get(int(b), global_mean) for b in test_books], dtype=float)

    # User + Item Biases control baseline (non-latent additive baseline from SVD bias terms)
    pred_bias = np.full(len(test_users), svd_model.global_mean, dtype=float)
    for idx_row, (u, b) in enumerate(zip(test_users, test_books)):
        ui = svd_model.user_id_to_idx.get(int(u), -1)
        bi = svd_model.book_id_to_idx.get(int(b), -1)
        val = svd_model.global_mean
        if ui >= 0:
            val += float(svd_model.user_bias[ui])
        if bi >= 0:
            val += float(svd_model.item_bias[bi])
        pred_bias[idx_row] = float(np.clip(val, 1.0, 5.0))

    print("  -> Predicting test ratings with Scikit-learn SVD...")
    pred_svd = svd_model.predict_batch(test_users, test_books).astype(float)

    print("  -> Predicting test ratings with TensorFlow NCF...")
    pred_tf = tf_model.predict_batch(test_users, test_books).astype(float)

    train_by_user: dict[int, dict[int, float]] = {}
    for uid, grp in train_df.groupby("user_id", sort=False):
        train_by_user[int(uid)] = dict(zip(grp["book_id"].astype(int), grp["rating"].astype(float)))

    print("  -> Predicting test ratings with Content-Based TF-IDF (train-only priors)...")
    pred_cb = np.empty(len(test_df), dtype=float)
    for uid, grp in test_df.groupby("user_id", sort=False):
        u_hist = train_by_user.get(int(uid), {})
        pred_cb[grp.index.values] = content_model.predict_ratings_for_user(
            u_hist, grp["book_id"].values
        )

    pred_hybrid = np.clip(0.45 * pred_cb + 0.35 * pred_tf + 0.20 * pred_svd, 1.0, 5.0)

    rating_pred_map = {
        "Popularity Baseline": pred_pop,
        "User + Item Biases": pred_bias,
        "Content-Based (TF-IDF)": pred_cb,
        "Collaborative (Sklearn SVD)": pred_svd,
        "Neural CF (TensorFlow)": pred_tf,
        "Hybrid AI System": pred_hybrid,
    }

    accuracy_results = {}
    for name, preds in rating_pred_map.items():
        accuracy_results[name] = {
            "rmse": round(_rmse(y_true, preds), 4),
            "mae": round(_mae(y_true, preds), 4),
        }
        print(f"     {name:28s} | RMSE: {accuracy_results[name]['rmse']:.4f} | MAE: {accuracy_results[name]['mae']:.4f}")

    # ------------------------------------------------------------------
    # 2. Primary Full-Pool Ranking Evaluation (All 1,385 Unseen CF Books)
    #    Derives K = 3, 5, 10, 20 from ONE ranking per reader.
    #    Evaluates both Known-User Offline CF and Live Online Profile paths.
    # ------------------------------------------------------------------
    cf_book_pool = np.array(sorted(svd_model.book_id_to_idx.keys()), dtype=int)
    total_cf_books = len(cf_book_pool)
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

    print(f"  -> Running Full-Pool Ranking (all {total_cf_books:,} CF books, K={K_VALUES}) across {len(sampled_users)} readers...")

    ranking_models = [
        "Popularity Baseline",
        "Content-Based (TF-IDF)",
        "Collaborative (Sklearn SVD)",
        "Neural CF (TensorFlow)",
        "Hybrid AI System",
    ]
    live_models = [
        "Live Content-Based",
        "Live Hybrid AI",
    ]
    all_tracked = ranking_models + live_models

    buckets = {
        m: {k: {"prec": [], "rec": [], "ndcg": [], "genres": [], "catalog": set()} for k in K_VALUES}
        for m in all_tracked
    }

    pop_pool_scores = np.array([book_bayes_map.get(int(b), global_mean) for b in cf_book_pool], dtype=float)
    cb_pool_idx = np.array([content_model.book_id_to_idx[int(b)] for b in cf_book_pool], dtype=int)
    unseen_counts: list[int] = []

    for uid in sampled_users:
        uid = int(uid)
        u_train = train_by_user.get(uid, {})
        u_test_grp = test_by_user[uid]
        relevant_items = set(
            u_test_grp[u_test_grp["rating"] >= RELEVANT_RATING_THRESHOLD]["book_id"].astype(int).values
        )
        seen_train = set(u_train.keys())
        unseen_mask = np.array([int(b) not in seen_train for b in cf_book_pool], dtype=bool)
        unseen_books = cf_book_pool[unseen_mask]
        unseen_counts.append(len(unseen_books))
        u_arr = np.full(len(unseen_books), uid, dtype=int)

        # Offline known-user scores over all unseen titles from the 1,385-book CF catalog (raw unclipped ranking)
        sc_pop = pop_pool_scores[unseen_mask]
        cb_all = content_model.score_all_for_user(u_train, exclude_ids=seen_train)
        sc_cb = cb_all[cb_pool_idx[unseen_mask]]
        sc_svd = svd_model.predict_batch(u_arr, unseen_books, clip=False).astype(float)
        sc_tf = tf_model.predict_batch(u_arr, unseen_books, clip=False).astype(float)
        sc_hybrid = 0.45 * _n01(sc_cb) + 0.35 * _n01(sc_tf) + 0.20 * _n01(sc_svd)

        # Offline simulation of warm profiles without user-ID lookup (Ridge SVD + L2 neural embeddings)
        live_svd_dict = svd_model.predict_all_for_live_user(u_train, clip=False)
        live_tf_dict = tf_model.predict_all_for_live_user(u_train, clip=False)
        sc_svd_live = np.array([live_svd_dict.get(int(b), svd_model.global_mean) for b in unseen_books], dtype=float)
        sc_tf_live = np.array([live_tf_dict.get(int(b), tf_model.global_mean) for b in unseen_books], dtype=float)
        sc_hybrid_live = 0.45 * _n01(sc_cb) + 0.35 * _n01(sc_tf_live) + 0.20 * _n01(sc_svd_live)

        score_dict = {
            "Popularity Baseline": sc_pop,
            "Content-Based (TF-IDF)": sc_cb,
            "Collaborative (Sklearn SVD)": sc_svd,
            "Neural CF (TensorFlow)": sc_tf,
            "Hybrid AI System": sc_hybrid,
            "Live Content-Based": sc_cb,
            "Live Hybrid AI": sc_hybrid_live,
        }

        for m, sc in score_dict.items():
            order = np.lexsort((unseen_books, -sc))
            ranked_20 = [int(unseen_books[i]) for i in order[:20]]
            for k in K_VALUES:
                top_k = ranked_20[:k]
                hits = sum(1 for b in top_k if b in relevant_items)
                buckets[m][k]["prec"].append(hits / k)
                buckets[m][k]["rec"].append(hits / len(relevant_items))
                buckets[m][k]["ndcg"].append(_ndcg_at_k(top_k, relevant_items, k))
                buckets[m][k]["genres"].append(len({book_primary_genre.get(b, "Other") for b in top_k}))
                buckets[m][k]["catalog"].update(top_k)

    def _summarize_bucket(m_name: str, k: int) -> dict:
        b = buckets[m_name][k]
        return {
            "k": k,
            "precision": round(float(np.mean(b["prec"])), 4),
            "recall": round(float(np.mean(b["rec"])), 4),
            "ndcg": round(float(np.mean(b["ndcg"])), 4),
            "coverage_pct": round(len(b["catalog"]) / total_cf_books * 100.0, 2),
            "avg_genres": round(float(np.mean(b["genres"])), 2),
            "distinct_titles": len(b["catalog"]),
        }

    final_models = {}
    for m in ranking_models:
        k10 = _summarize_bucket(m, EVAL_TOP_K)
        final_models[m] = {
            "rmse": accuracy_results[m]["rmse"],
            "mae": accuracy_results[m]["mae"],
            "precision_at_10": k10["precision"],
            "recall_at_10": k10["recall"],
            "ndcg_at_10": k10["ndcg"],
            "catalog_coverage_pct": k10["coverage_pct"],
            "avg_unique_genres_top10": k10["avg_genres"],
            "distinct_titles_top10": k10["distinct_titles"],
        }
        print(
            f"     [Full CF Pool K=10] {m:28s} | P@10={k10['precision']:.4f} "
            f"| R@10={k10['recall']:.4f} | NDCG@10={k10['ndcg']:.4f} "
            f"| Cov={k10['coverage_pct']:.1f}% | Genres={k10['avg_genres']:.2f}"
        )

    topk_unified = {
        "hybrid_offline": [_summarize_bucket("Hybrid AI System", k) for k in K_VALUES],
        "content_offline": [_summarize_bucket("Content-Based (TF-IDF)", k) for k in K_VALUES],
        "hybrid_live": [_summarize_bucket("Live Hybrid AI", k) for k in K_VALUES],
        "content_live": [_summarize_bucket("Live Content-Based", k) for k in K_VALUES],
    }

    print("\n  Offline Simulation of Warm Profiles Without User-ID Lookup (K=10):")
    for m in live_models:
        k10 = _summarize_bucket(m, 10)
        print(
            f"     {m:28s} | P@10={k10['precision']:.4f} | R@10={k10['recall']:.4f} "
            f"| NDCG@10={k10['ndcg']:.4f} | Cov={k10['coverage_pct']:.1f}% | Genres={k10['avg_genres']:.2f}"
        )

    results = {
        "evaluation_protocol": {
            "test_ratings_evaluated": int(len(test_df)),
            "ranking_users_sampled": int(len(sampled_users)),
            "top_k": EVAL_TOP_K,
            "k_values": K_VALUES,
            "relevant_threshold": RELEVANT_RATING_THRESHOLD,
            "candidate_pool_type": "all_unseen_from_cf_catalog",
            "cf_pool_size": int(total_cf_books),
            "unseen_candidates_min": int(min(unseen_counts)) if unseen_counts else 0,
            "unseen_candidates_max": int(max(unseen_counts)) if unseen_counts else 0,
            "rating_error_clipping": "clipped_1_to_5",
            "ranking_score_clipping": "unclipped_raw",
            "content_priors": "train_only_base_1400",
            "warm_profile_note": "Offline simulation of warm profiles (77–138 training ratings) without user-ID lookup; distinct from brand-new user generalization.",
        },
        "rating_estimators": accuracy_results,
        "models": final_models,
        "warm_profile_simulation_k10": {
            "Content-Based (TF-IDF, profile)": _summarize_bucket("Live Content-Based", 10),
            "Hybrid AI (warm profile, no user-ID lookup)": _summarize_bucket("Live Hybrid AI", 10),
        },
        "topk_sensitivity": topk_unified,
        "tf_training_history": tf_model.history,
    }

    out_json = REPORTS_DIR / "evaluation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  -> Saved unified evaluation metrics to {out_json}")

    generate_evaluation_charts(results)
    return results


def generate_evaluation_charts(results: dict) -> None:
    """Generate publication-quality thesis figures 02..06 saved to reports/figures/."""
    sns.set_theme(style="whitegrid")
    models = list(results["models"].keys())
    short_labels = ["Popularity\nBaseline", "Content-Based\n(TF-IDF)", "Collaborative\n(Sklearn SVD)", "Neural CF\n(TensorFlow)", "Hybrid AI\nSystem"]
    palette = ["#94A3B8", "#0EA5E9", "#10B981", "#0F172A", "#2563EB"]

    # Figure 2: TensorFlow NCF Learning Curve (with explicit best-epoch marker)
    hist = results.get("tf_training_history", {})
    if hist and "rmse" in hist and "val_rmse" in hist:
        epochs = list(range(1, len(hist["rmse"]) + 1))
        val_arr = hist["val_rmse"]
        best_idx = int(np.argmin(val_arr))
        best_ep = epochs[best_idx]
        best_val = float(val_arr[best_idx])

        fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=180)
        ax.plot(epochs, hist["rmse"], marker="o", linewidth=2.3, color="#0F172A", label="Training RMSE")
        ax.plot(epochs, val_arr, marker="s", linewidth=2.3, color="#2563EB", label="Validation RMSE")
        ax.scatter([best_ep], [best_val], s=110, color="#D97706", edgecolor="#0F172A", zorder=5, label=f"Best Val (Epoch {best_ep}: {best_val:.4f})")
        ax.annotate(
            f"Best: {best_val:.4f}\n(Epoch {best_ep})",
            xy=(best_ep, best_val),
            xytext=(best_ep + 0.35, best_val - 0.045),
            fontsize=8.8,
            fontweight="bold",
            color="#92400E",
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.4),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#D97706"),
        )
        ax.set_title("TensorFlow Neural Collaborative Filtering — Learning Curve", fontsize=13, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Training Epoch", fontsize=11)
        ax.set_ylabel("Root Mean Squared Error (RMSE)", fontsize=11)
        ax.set_xticks(epochs)
        ax.legend(frameon=True, loc="lower left")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "02_tf_training_curve.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: Prediction Error Comparison (all 6 rating estimators incl. User+Item Biases control)
    est_dict = results.get("rating_estimators", results["models"])
    est_names = list(est_dict.keys())
    est_labels = [
        n.replace("Popularity Baseline", "Item Mean\nBaseline")
         .replace("User + Item Biases", "User + Item\nBiases")
         .replace("Content-Based (TF-IDF)", "Content-Based\n(TF-IDF)")
         .replace("Collaborative (Sklearn SVD)", "Sklearn\nSVD")
         .replace("Neural CF (TensorFlow)", "TensorFlow\nNCF")
         .replace("Hybrid AI System", "Hybrid AI\nSystem")
        for n in est_names
    ]
    est_palette = ["#94A3B8", "#64748B", "#0EA5E9", "#10B981", "#0F172A", "#2563EB"][: len(est_names)]
    rmses = [est_dict[m]["rmse"] for m in est_names]
    maes = [est_dict[m]["mae"] for m in est_names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    b1 = axes[0].bar(est_labels, rmses, color=est_palette, edgecolor="#0F172A", linewidth=0.8)
    axes[0].set_title("Rating Prediction Error — RMSE (Lower is Better)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[0].set_ylabel("RMSE", fontsize=11)
    axes[0].set_ylim(0, max(rmses) * 1.18)
    axes[0].tick_params(axis="x", labelsize=8.8)
    for bar, val in zip(b1, rmses):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    b2 = axes[1].bar(est_labels, maes, color=est_palette, edgecolor="#0F172A", linewidth=0.8)
    axes[1].set_title("Rating Prediction Error — MAE (Lower is Better)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[1].set_ylabel("MAE", fontsize=11)
    axes[1].set_ylim(0, max(maes) * 1.18)
    axes[1].tick_params(axis="x", labelsize=8.8)
    for bar, val in zip(b2, maes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Known-User Top-10 Ranking over Unseen CF Candidates (unclipped raw scores, 4 decimals)
    x = np.arange(len(models))
    width = 0.26
    p10 = [results["models"][m]["precision_at_10"] for m in models]
    r10 = [results["models"][m]["recall_at_10"] for m in models]
    n10 = [results["models"][m]["ndcg_at_10"] for m in models]
    cf_pool = int(results.get("evaluation_protocol", {}).get("cf_pool_size", 1385))

    fig, ax = plt.subplots(figsize=(11.8, 5.1), dpi=180)
    rects1 = ax.bar(x - width, p10, width, label="Precision@10", color="#0F172A", edgecolor="#0F172A", linewidth=0.7)
    rects2 = ax.bar(x, r10, width, label="Recall@10", color="#0EA5E9", edgecolor="#0F172A", linewidth=0.7)
    rects3 = ax.bar(x + width, n10, width, label="NDCG@10", color="#2563EB", edgecolor="#0F172A", linewidth=0.7)

    ax.set_title(f"Known-User Top-10 Ranking over Unseen CF Candidates ({cf_pool:,}-Book Catalog)", fontsize=13, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, max(p10 + r10 + n10) * 1.28)
    ax.legend(frameon=True)

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_ranking_metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Beyond-Accuracy — Catalog Reach (% of 1,385 CF Catalog) & Primary Genre Count
    cov = [results["models"][m]["catalog_coverage_pct"] for m in models]
    div = [results["models"][m]["avg_unique_genres_top10"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)
    b3 = axes[0].bar(short_labels, cov, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[0].set_title(f"Catalog Reach (% of {cf_pool:,}-Book CF Catalog)", fontsize=12, fontweight="bold", color="#0F172A")
    axes[0].set_ylabel(f"Distinct Books / {cf_pool:,} (%)", fontsize=10.5)
    axes[0].set_ylim(0, max(cov) * 1.20 + 2)
    for bar, val in zip(b3, cov):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    b4 = axes[1].bar(short_labels, div, color=palette, edgecolor="#0F172A", linewidth=0.8)
    axes[1].set_title("Average Unique Primary Genres per Top-10 List", fontsize=12, fontweight="bold", color="#0F172A")
    axes[1].set_ylabel("Unique Primary Genres (Count)", fontsize=10.5)
    axes[1].set_ylim(0, max(div) * 1.25 + 0.4)
    for bar, val in zip(b4, div):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_coverage_and_diversity.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Unified Top-K Sensitivity (Offline Known-User Hybrid — single unclipped ranking)
    hyb = results["topk_sensitivity"]["hybrid_offline"]
    ks = [r["k"] for r in hyb]
    prec = [r["precision"] for r in hyb]
    rec = [r["recall"] for r in hyb]
    ndcg = [r["ndcg"] for r in hyb]
    cov_k = [r["coverage_pct"] for r in hyb]
    gen_k = [r["avg_genres"] for r in hyb]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=200)
    axes[0].plot(ks, prec, marker="o", linewidth=2.3, color="#2563EB", label="Precision@K")
    axes[0].plot(ks, rec, marker="s", linewidth=2.3, color="#0F172A", label="Recall@K")
    axes[0].plot(ks, ndcg, marker="^", linewidth=2.3, color="#D97706", label="NDCG@K")
    for xk, p, r, n in zip(ks, prec, rec, ndcg):
        n_dx = -4 if xk == 3 else (6 if xk == 5 else 0)
        p_dx = -4 if xk == 3 else (6 if xk == 5 else 0)
        axes[0].annotate(f"{n:.3f}", (xk, n), textcoords="offset points", xytext=(n_dx, 9), ha="center", fontsize=8.3, color="#92400E", fontweight="bold")
        axes[0].annotate(f"{p:.3f}", (xk, p), textcoords="offset points", xytext=(p_dx, -15), ha="center", fontsize=8.3, color="#1D4ED8", fontweight="bold")
        r_dy = 9 if xk == 20 else -14
        axes[0].annotate(f"{r:.3f}", (xk, r), textcoords="offset points", xytext=(0, r_dy), ha="center", fontsize=8.3, color="#0F172A", fontweight="bold")
    axes[0].set_title("Offline Known-User Hybrid: Ranking Quality vs. K", fontsize=11.8, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Recommendation List Length (K)", fontsize=10.5)
    axes[0].set_ylabel("Score", fontsize=10.5)
    axes[0].set_xticks(ks)
    axes[0].set_xlim(1.8, 21.5)
    axes[0].set_ylim(0, max(ndcg) * 1.26)
    axes[0].legend(frameon=True, loc="upper right")

    ax2 = axes[1]
    xp = np.arange(len(ks))
    bars = ax2.bar(xp, cov_k, width=0.52, color="#EFF6FF", edgecolor="#2563EB", linewidth=1.5, label=f"Catalog Reach (% of {cf_pool:,})")
    for bar, val in zip(bars, cov_k):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(2.2, val * 0.45), f"{val:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1D4ED8")
    ax2.set_title("Offline Known-User Hybrid: Reach & Genre Count vs. K", fontsize=11.8, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Recommendation List Length (K)", fontsize=10.5)
    ax2.set_ylabel(f"Catalog Reach (% of {cf_pool:,})", fontsize=10.5, color="#1D4ED8")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"Top-{k}" for k in ks])
    ax2.set_ylim(0, max(cov_k) * 1.28 + 4)

    ax2_r = ax2.twinx()
    ax2_r.plot(xp, gen_k, marker="D", linewidth=2.3, color="#D97706", label="Avg Unique Primary Genres")
    for xi, g in zip(xp, gen_k):
        ax2_r.annotate(
            f"{g:.2f}",
            (xi, g),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.8,
            color="#92400E",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
    ax2_r.set_ylabel("Avg Unique Primary Genres", fontsize=10.5, color="#92400E")
    ax2_r.set_ylim(0, max(gen_k) * 1.32 + 0.5)
    ax2_r.grid(False)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=True, loc="upper left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_topk_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved 5 unified evaluation figures (02..06) into {FIGURES_DIR}")


if __name__ == "__main__":
    books_df = pd.read_csv(PROCESSED_DATA_DIR / "books_clean.csv")
    base_books = books_df[books_df["book_id"] <= 10000].copy()
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_ratings.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_ratings.csv")

    cb = ContentBasedRecommender().fit(base_books, train_priors_df=train_df)
    svd = SVDCollaborativeRecommender.load()
    tf_ncf = NeuralCollaborativeRecommender.load()

    evaluate_all_models(base_books, train_df, test_df, cb, svd, tf_ncf)
