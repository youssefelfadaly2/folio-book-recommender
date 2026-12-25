"""
Additional Thesis Research Experiments (Chapter 9):
1. Top-K Sensitivity Analysis (K = 3, 5, 10, 20)
   Measures Precision@K, Recall@K, NDCG@K, Catalog Coverage (%), and
   Genre Diversity across list sizes using the exact evaluation protocol.
2. REST API Response Time Benchmark (milliseconds)
   Measures Mean, Median, P95, Min, and Max HTTP latency over 25 warm
   requests across 6 core Folio API endpoints.

Outputs:
- reports/research_benchmarks.json
- reports/figures/06_topk_sensitivity.png
- reports/figures/07_api_latency_benchmark.png
"""

import asyncio
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    EVAL_MAX_USERS,
    RANDOM_SEED,
)
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender


K_VALUES = [3, 5, 10, 20]
LATENCY_RUNS = 25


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
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-8)


def run_topk_sensitivity(
    books_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    content_model: ContentBasedRecommender,
    svd_model: SVDCollaborativeRecommender,
    tf_model: NeuralCollaborativeRecommender,
) -> dict:
    """Evaluate Hybrid AI, Content-Based, and TensorFlow NCF across K = 3, 5, 10, 20."""
    print("\n=== [1/2] Running Top-K Sensitivity Analysis (K = 3, 5, 10, 20) ===")
    rng = np.random.default_rng(RANDOM_SEED)

    train_by_user: dict[int, dict[int, float]] = {}
    for uid, grp in train_df.groupby("user_id", sort=False):
        train_by_user[int(uid)] = dict(zip(grp["book_id"].astype(int), grp["rating"].astype(float)))

    test_by_user: dict[int, pd.DataFrame] = {
        int(uid): grp for uid, grp in test_df.groupby("user_id", sort=False)
    }

    cf_book_pool = np.array(sorted(svd_model.book_id_to_idx.keys()), dtype=int)
    book_primary_genre = dict(zip(books_df["book_id"].astype(int), books_df["primary_genre"]))

    eligible_users = [
        uid for uid, grp in test_by_user.items()
        if int((grp["rating"] >= RELEVANT_RATING_THRESHOLD).sum()) >= 3
    ]
    if len(eligible_users) > EVAL_MAX_USERS:
        sampled_users = rng.choice(eligible_users, size=EVAL_MAX_USERS, replace=False)
    else:
        sampled_users = np.array(eligible_users, dtype=int)

    tracked = ["hybrid", "content", "tf_ncf"]
    metrics = {
        m: {
            k: {"prec": [], "rec": [], "ndcg": [], "genres": [], "catalog": set()}
            for k in K_VALUES
        }
        for m in tracked
    }

    for uid in sampled_users:
        uid = int(uid)
        u_train = train_by_user.get(uid, {})
        u_test_grp = test_by_user[uid]
        relevant_items = set(
            u_test_grp[u_test_grp["rating"] >= RELEVANT_RATING_THRESHOLD]["book_id"].astype(int).values
        )
        test_items = set(u_test_grp["book_id"].astype(int).values)
        seen_or_test = set(u_train.keys()) | test_items

        n_neg = max(20, 100 - len(test_items))
        neg_candidates = [
            b for b in rng.choice(cf_book_pool, size=n_neg * 2, replace=False)
            if int(b) not in seen_or_test
        ][:n_neg]
        candidates = np.array(list(test_items) + [int(b) for b in neg_candidates], dtype=int)
        u_arr = np.full(len(candidates), uid, dtype=int)

        cb_all = content_model.score_all_for_user(u_train)
        sc_cb = np.array([cb_all[content_model.book_id_to_idx[int(b)]] for b in candidates], dtype=float)
        sc_svd = svd_model.predict_batch(u_arr, candidates).astype(float)
        sc_tf = tf_model.predict_batch(u_arr, candidates).astype(float)
        sc_hybrid = 0.45 * _n01(sc_cb) + 0.35 * _n01(sc_tf) + 0.20 * _n01(sc_svd)

        score_map = {"hybrid": sc_hybrid, "content": sc_cb, "tf_ncf": sc_tf}

        for m, sc in score_map.items():
            full_order = [int(candidates[i]) for i in np.argsort(-sc)]
            for k in K_VALUES:
                top_k = full_order[:k]
                hits = sum(1 for b in top_k if b in relevant_items)
                metrics[m][k]["prec"].append(hits / k)
                metrics[m][k]["rec"].append(hits / len(relevant_items))
                metrics[m][k]["ndcg"].append(_ndcg_at_k(top_k, relevant_items, k))
                metrics[m][k]["genres"].append(len({book_primary_genre.get(b, "Other") for b in top_k}))
                metrics[m][k]["catalog"].update(top_k)

    total_cf_books = len(cf_book_pool)
    summary = {}
    for m in tracked:
        rows = []
        for k in K_VALUES:
            bucket = metrics[m][k]
            row = {
                "k": k,
                "precision": round(float(np.mean(bucket["prec"])), 4),
                "recall": round(float(np.mean(bucket["rec"])), 4),
                "ndcg": round(float(np.mean(bucket["ndcg"])), 4),
                "coverage_pct": round(len(bucket["catalog"]) / total_cf_books * 100.0, 2),
                "avg_genres": round(float(np.mean(bucket["genres"])), 2),
            }
            rows.append(row)
        summary[m] = rows

    print("  Hybrid AI Top-K Sensitivity:")
    for r in summary["hybrid"]:
        print(
            f"    K={r['k']:2d} | P@K={r['precision']:.4f} | R@K={r['recall']:.4f} "
            f"| NDCG@K={r['ndcg']:.4f} | Cov={r['coverage_pct']:.2f}% | Genres={r['avg_genres']:.2f}"
        )
    return summary


async def _asgi_get(app, path: str, query_string: str = "") -> int:
    """Invoke a Starlette ASGI GET route in-process and return HTTP status code."""
    status_code = 0

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": [(b"host", b"127.0.0.1:8501")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8501),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]

    await app(scope, receive, send)
    return status_code


def run_api_latency_benchmark() -> list[dict]:
    """Measure end-to-end Starlette API + SQLite + AI inference response times in ms."""
    print(f"\n=== [2/2] Running API Latency Benchmark ({LATENCY_RUNS} warm runs / endpoint) ===")
    import web_app

    db, _ = web_app.get_engine()
    demos = {u["username"]: u["user_id"] for u in db.list_demo_users()}
    active_uid = demos.get("demo_fantasy", 1)
    cold_uid = demos.get("demo_new_user", 4)

    scenarios = [
        ("Hybrid AI (Active Reader)", "/api/recommendations", f"user_id={active_uid}&algorithm=hybrid&limit=12"),
        ("Cold-Start (New Reader)", "/api/recommendations", f"user_id={cold_uid}&algorithm=hybrid&limit=12"),
        ("TensorFlow NCF (Active)", "/api/recommendations", f"user_id={active_uid}&algorithm=tf_ncf&limit=12"),
        ("Explore New Genres", "/api/explore", f"user_id={active_uid}&limit=8"),
        ("Similar Books (Item-Item)", "/api/books/1/similar", "limit=8"),
        ("Catalog Search (SQLite)", "/api/books/search", "q=Atomic+Habits&limit=20"),
    ]

    async def _measure_all():
        results = []
        for label, path, qs in scenarios:
            # 2 warm-up calls
            for _ in range(2):
                code = await _asgi_get(web_app.app, path, qs)
                assert code == 200, f"Unexpected HTTP {code} on {path}?{qs}"

            times_ms = []
            for _ in range(LATENCY_RUNS):
                t0 = time.perf_counter()
                code = await _asgi_get(web_app.app, path, qs)
                dt = (time.perf_counter() - t0) * 1000.0
                assert code == 200, f"Unexpected HTTP {code} on {path}?{qs}"
                times_ms.append(dt)

            arr = np.array(times_ms, dtype=float)
            row = {
                "label": label,
                "endpoint": f"{path}?{qs}",
                "runs": LATENCY_RUNS,
                "mean_ms": round(float(np.mean(arr)), 2),
                "median_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(np.min(arr)), 2),
                "max_ms": round(float(np.max(arr)), 2),
            }
            results.append(row)
            print(
                f"    {label:28s} | mean={row['mean_ms']:6.2f} ms "
                f"| p95={row['p95_ms']:6.2f} ms | range=[{row['min_ms']:.2f}, {row['max_ms']:.2f}] ms"
            )
        return results

    return asyncio.run(_measure_all())


def generate_benchmark_charts(topk_summary: dict, latency_rows: list[dict]) -> None:
    """Save thesis-ready Top-K Sensitivity and API Latency figures."""
    sns.set_theme(style="whitegrid")
    forest = "#2563EB"
    ochre = "#D97706"
    slate = "#0F172A"

    # ------------------------------------------------------------------
    # Figure 6: Top-K Sensitivity Analysis
    # ------------------------------------------------------------------
    hyb = topk_summary["hybrid"]
    ks = [r["k"] for r in hyb]
    prec = [r["precision"] for r in hyb]
    rec = [r["recall"] for r in hyb]
    ndcg = [r["ndcg"] for r in hyb]
    cov = [r["coverage_pct"] for r in hyb]
    genres = [r["avg_genres"] for r in hyb]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)

    axes[0].plot(ks, prec, marker="o", linewidth=2.3, color=forest, label="Precision@K")
    axes[0].plot(ks, rec, marker="s", linewidth=2.3, color=slate, label="Recall@K")
    axes[0].plot(ks, ndcg, marker="^", linewidth=2.3, color=ochre, label="NDCG@K")
    for x, p, r, n in zip(ks, prec, rec, ndcg):
        p_dy = 9 if x == 20 else -14
        axes[0].annotate(f"{p:.3f}", (x, p), textcoords="offset points", xytext=(0, p_dy), ha="center", fontsize=8.5, color=forest, fontweight="bold")
        axes[0].annotate(f"{r:.3f}", (x, r), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=slate, fontweight="bold")
        axes[0].annotate(f"{n:.3f}", (x, n), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=ochre, fontweight="bold")
    axes[0].set_title("Hybrid AI Ranking Quality vs. List Size (K)", fontsize=12, fontweight="bold", color="#16221E")
    axes[0].set_xlabel("Recommendation List Length (K)", fontsize=10.5)
    axes[0].set_ylabel("Score", fontsize=10.5)
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 0.88)
    axes[0].legend(frameon=True, loc="lower right")

    ax2 = axes[1]
    x_pos = np.arange(len(ks))
    bars = ax2.bar(x_pos, cov, width=0.52, color="#EFF6FF", edgecolor=forest, linewidth=1.5, label="Catalog Coverage (%)")
    for bar, val in zip(bars, cov):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(2.2, val * 0.45), f"{val:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color=forest)
    ax2.set_title("Catalog Coverage & Genre Diversity vs. K", fontsize=12, fontweight="bold", color="#16221E")
    ax2.set_xlabel("Recommendation List Length (K)", fontsize=10.5)
    ax2.set_ylabel("Catalog Coverage (%)", fontsize=10.5, color=forest)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Top-{k}" for k in ks])
    ax2.set_ylim(0, max(cov) * 1.25 + 4)

    ax2_r = ax2.twinx()
    ax2_r.plot(x_pos, genres, marker="D", linewidth=2.3, color=ochre, label="Avg Unique Genres")
    for xp, g in zip(x_pos, genres):
        ax2_r.annotate(
            f"{g:.2f}",
            (xp, g),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.8,
            color=ochre,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
    ax2_r.set_ylabel("Average Unique Genres", fontsize=10.5, color=ochre)
    ax2_r.set_ylim(0, max(genres) * 1.3 + 0.8)
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=True, loc="upper left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_topk_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 7: API Latency Benchmark (ms)
    # ------------------------------------------------------------------
    labels = [r["label"] for r in latency_rows][::-1]
    means = [r["mean_ms"] for r in latency_rows][::-1]
    p95s = [r["p95_ms"] for r in latency_rows][::-1]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=200)
    b1 = ax.barh(y + h / 2, means, height=h, color=forest, label="Mean Latency (ms)")
    b2 = ax.barh(y - h / 2, p95s, height=h, color=ochre, alpha=0.88, label="95th Percentile — P95 (ms)")

    max_val = max(p95s) if p95s else 10.0
    for bar, val in zip(b1, means):
        ax.text(val + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.8, fontweight="bold", color=forest)
    for bar, val in zip(b2, p95s):
        ax.text(val + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.8, color=ochre)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlabel("Response Time (milliseconds) — Lower is Faster", fontsize=10.5)
    ax.set_title(f"Folio REST API Response Time Evaluation ({LATENCY_RUNS} Warm Requests / Endpoint)", fontsize=12, fontweight="bold", color="#16221E")
    ax.set_xlim(0, max_val * 1.24)
    ax.legend(frameon=True, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_api_latency_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved 06_topk_sensitivity.png and 07_api_latency_benchmark.png to {FIGURES_DIR}")


def main():
    if "--charts-only" in sys.argv:
        with open(REPORTS_DIR / "research_benchmarks.json", "r", encoding="utf-8") as f:
            payload = json.load(f)
        generate_benchmark_charts(payload["topk_sensitivity"], payload["api_latency"])
        return

    books_df = pd.read_csv(PROCESSED_DATA_DIR / "books_clean.csv")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_ratings.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_ratings.csv")

    cb = ContentBasedRecommender.load()
    svd = SVDCollaborativeRecommender.load()
    tf_ncf = NeuralCollaborativeRecommender.load()

    topk_summary = run_topk_sensitivity(books_df, train_df, test_df, cb, svd, tf_ncf)
    latency_rows = run_api_latency_benchmark()

    payload = {
        "protocol": {
            "k_values": K_VALUES,
            "ranking_users_sampled": EVAL_MAX_USERS,
            "latency_runs_per_endpoint": LATENCY_RUNS,
        },
        "topk_sensitivity": topk_summary,
        "api_latency": latency_rows,
    }
    out_path = REPORTS_DIR / "research_benchmarks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved research benchmarks to {out_path}")

    generate_benchmark_charts(topk_summary, latency_rows)


if __name__ == "__main__":
    main()
