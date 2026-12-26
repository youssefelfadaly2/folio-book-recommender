"""
Real Local HTTP Loopback Latency Benchmark & Unified Research Summary.

Measures real HTTP response latency (Mean, Median P50, P95, Min, Max in ms) using
a persistent `requests.Session` (with real signed SessionMiddleware cookies) against
a live local Uvicorn server on 127.0.0.1 over 5 warm-ups + 100 serial GET calls per route.

Pulls unified Top-K Sensitivity results straight from reports/evaluation_results.json
so all thesis tables and web Benchmarks views remain 100% consistent.

Outputs:
- reports/research_benchmarks.json
- reports/figures/07_api_latency_benchmark.png
"""

import json
import socket
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import uvicorn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import REPORTS_DIR, FIGURES_DIR

WARMUP_RUNS = 5
TIMED_RUNS = 100


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_http_latency_benchmark() -> list[dict]:
    """Spin up a temporary local Uvicorn server and time real HTTP requests with cookies."""
    import web_app

    port = _pick_free_port()
    config = uvicorn.Config(web_app.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    # Wait until server responds
    for _ in range(120):
        try:
            r = requests.get(f"{base_url}/api/bootstrap", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.15)
    else:
        server.should_exit = True
        raise RuntimeError("Temporary Uvicorn server failed to start for HTTP latency benchmark.")

    print(f"\n=== Running Real Local HTTP Latency Benchmark ({TIMED_RUNS} serial calls / endpoint) ===")

    # Authenticated persistent sessions for active reader (Laila) and cold-start reader (Yousef)
    active_sess = requests.Session()
    resp_a = active_sess.post(f"{base_url}/api/demo/switch", json={"username": "demo_nonfiction"}, timeout=5)
    assert resp_a.status_code == 200, f"Demo switch failed: {resp_a.text}"

    cold_sess = requests.Session()
    resp_c = cold_sess.post(f"{base_url}/api/demo/switch", json={"username": "demo_new_user"}, timeout=5)
    assert resp_c.status_code == 200, f"Demo switch failed: {resp_c.text}"

    scenarios = [
        ("Hybrid AI route (16 books, UI default)", active_sess, "/api/recommendations?algorithm=hybrid&limit=16"),
        ("Cold-Start route (12 books)", cold_sess, "/api/recommendations?algorithm=hybrid&limit=12"),
        ("Neural Embeddings route (12 books)", active_sess, "/api/recommendations?algorithm=tf_ncf&limit=12"),
        ("Explore New Genres route (10 books)", active_sess, "/api/explore?limit=10"),
        ("Similar Books route (10 books)", active_sess, "/api/books/1/similar?limit=10"),
        ("Catalog Search route (SQLite)", active_sess, "/api/books/search?q=Atomic+Habits&limit=25"),
    ]

    results = []
    try:
        for label, sess, path in scenarios:
            url = f"{base_url}{path}"
            for _ in range(WARMUP_RUNS):
                r = sess.get(url, timeout=10)
                assert r.status_code == 200, f"HTTP {r.status_code} on {path}"
                payload = r.json()
                assert len(payload.get("books", [])) > 0, f"Empty books list on {path}"

            times_ms = []
            for _ in range(TIMED_RUNS):
                t0 = time.perf_counter()
                r = sess.get(url, timeout=10)
                _ = r.content
                dt = (time.perf_counter() - t0) * 1000.0
                assert r.status_code == 200, f"HTTP {r.status_code} on {path}"
                times_ms.append(dt)

            arr = np.array(times_ms, dtype=float)
            row = {
                "label": label,
                "endpoint": path,
                "runs": TIMED_RUNS,
                "mean_ms": round(float(np.mean(arr)), 2),
                "p50_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(np.min(arr)), 2),
                "max_ms": round(float(np.max(arr)), 2),
            }
            results.append(row)
            print(
                f"    {label:34s} | mean={row['mean_ms']:6.2f} ms | p50={row['p50_ms']:6.2f} ms "
                f"| p95={row['p95_ms']:6.2f} ms"
            )
    finally:
        active_sess.close()
        cold_sess.close()
        server.should_exit = True
        thread.join(timeout=5)

    return results


def generate_latency_chart(latency_rows: list[dict]) -> None:
    """Save thesis Figure 07: Real local HTTP loopback response time benchmark."""
    sns.set_theme(style="whitegrid")
    cobalt = "#2563EB"
    amber = "#D97706"

    labels = [r["label"] for r in latency_rows][::-1]
    means = [r["mean_ms"] for r in latency_rows][::-1]
    p95s = [r["p95_ms"] for r in latency_rows][::-1]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=200)
    b1 = ax.barh(y + h / 2, means, height=h, color=cobalt, label="Mean HTTP Latency (ms)")
    b2 = ax.barh(y - h / 2, p95s, height=h, color=amber, alpha=0.90, label="95th Percentile — P95 (ms)")

    max_val = max(p95s) if p95s else 10.0
    for bar, val in zip(b1, means):
        ax.text(val + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8")
    for bar, val in zip(b2, p95s):
        ax.text(val + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.8, color="#92400E")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Full-Route Local HTTP Loopback Response Time (ms) — Lower is Faster", fontsize=10.0)
    ax.set_title(f"Folio Local HTTP Response Time ({TIMED_RUNS} Serial Warm GETs per Scenario on 127.0.0.1)", fontsize=11.6, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max_val * 1.24)
    ax.legend(frameon=True, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_api_latency_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved 07_api_latency_benchmark.png to {FIGURES_DIR}")


def main():
    eval_path = REPORTS_DIR / "evaluation_results.json"
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_res = json.load(f)

    topk_unified = eval_res.get("topk_sensitivity", {})
    latency_rows = run_http_latency_benchmark()

    payload = {
        "protocol": {
            "method": "real_http_loopback_127_0_0_1",
            "warmup_runs": WARMUP_RUNS,
            "latency_runs_per_endpoint": TIMED_RUNS,
            "note": "Single-client serial warm GET requests using persistent requests.Session; excludes cold model startup, TLS, concurrent load, and external cover fetches.",
        },
        "topk_sensitivity": {
            "hybrid": topk_unified.get("hybrid_offline", []),
            "hybrid_live": topk_unified.get("hybrid_live", []),
            "content_offline": topk_unified.get("content_offline", []),
            "content_live": topk_unified.get("content_live", []),
        },
        "api_latency": latency_rows,
    }
    out_path = REPORTS_DIR / "research_benchmarks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved unified research benchmarks to {out_path}")

    generate_latency_chart(latency_rows)


if __name__ == "__main__":
    main()
