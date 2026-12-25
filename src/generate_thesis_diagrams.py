"""
Generate Accurate, Publication-Quality Thesis Diagrams & Brand Assets (300 DPI).

Produces thesis-ready figures in reports/figures/:
- 00_folio_logo.png                (Chapter 4: Name & Logo)
- 08_data_cleaning_before_after.png (Chapter 5: Honest Catalog Curation & Rating Filtering Funnel)
- 09_use_case_diagram.png          (Chapter 3: UML Use Case Diagram — clean system boundary)
- 10_system_architecture.png       (Chapter 4: Separated Offline Training vs. Live Inference Pipeline)
- 11_database_er_diagram.png       (Chapter 4/5: SQLite Entity-Relationship Diagram with FK & notes)
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Polygon, FancyArrowPatch

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, FIGURES_DIR

INK = "#0F172A"
INK_SUB = "#475569"
COBALT = "#2563EB"
COBALT_SOFT = "#EFF6FF"
AMBER = "#D97706"
AMBER_SOFT = "#FEF3C7"
SKY = "#0EA5E9"
SKY_SOFT = "#E0F2FE"
PAPER = "#FAFAFC"
BORDER = "#CBD5E1"


def generate_logo() -> None:
    """Figure 00: Folio Brand Logo & Mark."""
    fig, ax = plt.subplots(figsize=(6.8, 2.4), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    emblem = FancyBboxPatch((0.55, 0.72), 2.15, 2.15, boxstyle="round,pad=0.05,rounding_size=0.44", facecolor=COBALT, edgecolor="none")
    ax.add_patch(emblem)

    bx, by, bw, bh = 1.05, 1.15, 1.15, 1.32
    book = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.12", facecolor="none", edgecolor="#FFFFFF", linewidth=3.2)
    ax.add_patch(book)
    ax.plot([bx, bx + bw], [by + 0.28, by + 0.28], color="#FFFFFF", linewidth=2.8)
    ax.plot([bx + 0.22, bx + 0.54], [by + 0.96, by + 0.96], color="#FFFFFF", linewidth=2.3, solid_capstyle="round")
    ax.plot([bx + 0.22, bx + 0.54], [by + 0.72, by + 0.72], color="#FFFFFF", linewidth=2.3, solid_capstyle="round")

    ribbon = Polygon(
        [(bx + 0.68, by + bh), (bx + 0.96, by + bh), (bx + 0.96, by + 0.78), (bx + 0.82, by + 0.90), (bx + 0.68, by + 0.78)],
        closed=True,
        facecolor="#FBBF24",
        edgecolor="none",
    )
    ax.add_patch(ribbon)

    ax.text(3.15, 2.04, "Folio", fontsize=44, fontweight="bold", fontfamily="sans-serif", color=INK, va="center")
    ax.text(3.20, 1.08, "AI-BASED PERSONALIZED BOOK RECOMMENDATION SYSTEM", fontsize=9.0, fontweight="bold", color=INK_SUB, va="center")

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "00_folio_logo.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def generate_data_cleaning_chart() -> None:
    """Figure 08: Honest Book Catalog Curation & Rating Interaction Filtering Funnel."""
    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Honest Book Catalog Curation Stages (no fake zeros for dropped columns!)
    cat_stages = [
        "Raw Goodbooks-10k\n(books.csv)",
        "After English &\nBoxset Filter",
        "Top-Read Base\nCatalog",
        "CF-Eligible\n(>=15 Ratings)",
        "Product Catalog\n(+97 Contemporary)",
    ]
    cat_counts = [
        int(stats.get("raw_books_count", 10000)),
        int(stats.get("after_language_title_filter", 9334)),
        int(stats.get("catalog_books_count", 1400)),
        int(stats.get("cf_books_count", 1385)),
        int(stats.get("enriched_catalog_books_count", 1497)),
    ]
    cat_colors = ["#94A3B8", "#64748B", SKY, COBALT, AMBER]
    y = np.arange(len(cat_stages))
    bars_l = axes[0].barh(y, cat_counts, height=0.56, color=cat_colors, edgecolor=INK, linewidth=0.8)
    for yi, val in zip(y, cat_counts):
        axes[0].text(val + 180, yi, f"{val:,}", va="center", fontsize=9.2, fontweight="bold", color=INK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cat_stages, fontsize=9.2)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Books", fontsize=9.8)
    axes[0].set_title("Book Catalog Curation & Contemporary Enrichment", fontsize=11.5, fontweight="bold", color=INK)
    axes[0].set_xlim(0, max(cat_counts) * 1.18)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # Honest data-handling footnote inside plot
    unk_yr = int(stats.get("unknown_year_books", 0))
    bce_yr = int(stats.get("historical_bce_books", 0))
    axes[0].text(
        0.98, 0.04,
        f"Unused columns dropped (ISBN/lang); 16 genres engineered\nHistorical BCE dates preserved ({bce_yr}); missing years flagged ({unk_yr})",
        transform=axes[0].transAxes,
        ha="right", va="bottom",
        fontsize=7.6, color=INK_SUB,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=BORDER),
    )

    # Right panel: Interaction Filtering & Leak-Free 80/20 Split
    n_cf_users = int(stats.get("cf_users_count", 6000))
    n_cf_books = int(stats.get("cf_books_count", 1385))
    stages = [
        "Raw Ratings\n(53,424 users)",
        f"Active CF Subset\n({n_cf_users:,} × {n_cf_books:,})",
        "Training Split\n(80% per user)",
        "Held-Out Test\n(20% per user)",
    ]
    raw_vals = [
        int(stats["raw_ratings_count"]),
        int(stats["cf_ratings_count"]),
        int(stats["train_ratings_count"]),
        int(stats["test_ratings_count"]),
    ]
    counts_m = [v / 1e6 for v in raw_vals]
    colors_r = ["#94A3B8", SKY, COBALT, AMBER]
    bars = axes[1].bar(stages, counts_m, width=0.55, color=colors_r, edgecolor=INK, linewidth=0.8)
    for bar, val_raw in zip(bars, raw_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.14,
            f"{val_raw:,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=INK,
        )
    axes[1].set_ylabel("User–Book Ratings (Millions)", fontsize=9.8)
    axes[1].set_title("Goodbooks-10k Interaction Filtering & 80/20 Split", fontsize=11.5, fontweight="bold", color=INK)
    axes[1].set_ylim(0, max(counts_m) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].tick_params(axis="x", labelsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_data_cleaning_before_after.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_stick_actor(ax, cx: float, cy: float, label: str) -> None:
    head = Circle((cx, cy + 0.48), 0.18, facecolor="#FFFFFF", edgecolor=INK, linewidth=2.0)
    ax.add_patch(head)
    ax.plot([cx, cx], [cy + 0.30, cy - 0.22], color=INK, linewidth=2.0)
    ax.plot([cx - 0.30, cx + 0.30], [cy + 0.12, cy + 0.12], color=INK, linewidth=2.0)
    ax.plot([cx, cx - 0.24], [cy - 0.22, cy - 0.64], color=INK, linewidth=2.0)
    ax.plot([cx, cx + 0.24], [cy - 0.22, cy - 0.64], color=INK, linewidth=2.0)
    ax.text(cx, cy - 0.80, label, ha="center", va="top", fontsize=9.4, fontweight="bold", color=INK)


def generate_use_case_diagram() -> None:
    """Figure 09: Clean UML Use Case Diagram (internal AI & SQLite remain inside system boundary)."""
    fig, ax = plt.subplots(figsize=(11.2, 7.8), dpi=240)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 9.8)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    boundary = FancyBboxPatch((3.4, 0.45), 8.9, 8.85, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=PAPER, edgecolor=COBALT, linewidth=2.0)
    ax.add_patch(boundary)
    ax.text(7.85, 8.98, "Folio — AI Book Recommendation System (Web UI + API + ML Engine + SQLite)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COBALT)

    # Distinct permission roles only: Unauthenticated Visitor -> Authenticated Reader -> Examiner (Research Mode)
    _draw_stick_actor(ax, 1.4, 7.75, "Visitor\n(Public)")
    _draw_stick_actor(ax, 1.4, 4.70, "Signed-In\nReader")
    _draw_stick_actor(ax, 1.4, 1.65, "Examiner\n(Research Mode)")

    ax.add_patch(FancyArrowPatch((1.4, 5.45), (1.4, 6.20), arrowstyle="-|>", mutation_scale=14, color=INK, linewidth=1.6))
    ax.add_patch(FancyArrowPatch((1.4, 2.40), (1.4, 3.15), arrowstyle="-|>", mutation_scale=14, color=INK, linewidth=1.6))

    use_cases = [
        (7.85, 8.20, "Register Account / Sign In / Switch Theme", "visitor"),
        (7.85, 7.30, "Search, Sort & Inspect Catalog Books", "visitor"),
        (7.85, 6.40, "Discover Similar Books (Item-to-Item)", "visitor"),
        (7.85, 5.45, "View Personalized Hybrid Recommendations", "reader"),
        (7.85, 4.55, "Rate Books (1–5 Stars) & Manage Reading Shelf", "reader"),
        (7.85, 3.65, "Edit Favorite Genres & Sign Out", "reader"),
        (7.85, 2.75, "Explore New Genres Outside Profile", "reader"),
        (7.85, 1.75, "Compare Algorithms & Switch Demo Profiles", "examiner"),
        (7.85, 0.92, "Inspect Offline & HTTP Latency Benchmarks", "examiner"),
    ]

    actor_y = {"visitor": 7.75, "reader": 4.70, "examiner": 1.65}
    line_col = {"visitor": INK_SUB, "reader": COBALT, "examiner": AMBER}

    for ux, uy, text, role in use_cases:
        oval = Ellipse((ux, uy), width=7.5, height=0.64, facecolor="#FFFFFF", edgecolor=line_col[role], linewidth=1.5)
        ax.add_patch(oval)
        ax.text(ux, uy, text, ha="center", va="center", fontsize=9.1, color=INK)
        ax.plot([1.82, ux - 3.75], [actor_y[role], uy], color=line_col[role], linewidth=1.25)

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "09_use_case_diagram.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, subtitle, bg, edge, title_color=INK):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor=bg, edgecolor=edge, linewidth=1.7)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", fontsize=8.0, color=INK_SUB)


def generate_architecture_diagram() -> None:
    """Figure 10: System Architecture separating Offline Training from Live Online Inference."""
    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    total_books = int(stats.get("enriched_catalog_books_count", 1497))

    fig, ax = plt.subplots(figsize=(13.6, 7.9), dpi=240)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 8.85)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(7.2, 8.50, "Folio System Architecture — Offline Training Pipeline & Live Serving Runtime", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)

    # TOP BAND: Offline Training & Artifact Generation
    off_box = FancyBboxPatch((0.30, 6.00), 13.80, 2.05, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=PAPER, edgecolor=BORDER, linewidth=1.5, linestyle="--")
    ax.add_patch(off_box)
    ax.text(0.55, 7.79, "OFFLINE TRAINING & EVALUATION PIPELINE (run_pipeline.py + enrich_modern_books.py)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=INK_SUB)

    _draw_box(ax, 0.55, 6.23, 2.85, 1.25, "Goodbooks-10k + Enrichment", "1,400 Base + 97 Contemporary\nPer-User 80/20 Split", "#FFFFFF", SKY, INK)
    _draw_box(ax, 4.05, 6.23, 3.05, 1.25, "Offline Model Training", "TF-IDF (8k) • TruncatedSVD (35)\nKeras GMF+MLP (90/10 Val)", "#FFFFFF", COBALT, COBALT)
    _draw_box(ax, 7.75, 6.23, 2.85, 1.25, "Saved Model Artifacts", "content_based.joblib\ncollaborative_svd.joblib\nncf_model.keras + ncf_meta.joblib", AMBER_SOFT, AMBER, INK)
    _draw_box(ax, 11.20, 6.23, 2.65, 1.25, "Offline Reports", "Full-Pool Top-K & RMSE\nHTTP Latency + Figures", "#FFFFFF", INK_SUB, INK)

    ar_off = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=INK_SUB)
    ax.add_patch(FancyArrowPatch((3.45, 6.85), (4.00, 6.85), **ar_off))
    ax.add_patch(FancyArrowPatch((7.15, 6.85), (7.70, 6.85), **ar_off))
    ax.add_patch(FancyArrowPatch((10.65, 6.85), (11.15, 6.85), **ar_off))

    # BOTTOM BAND: Live Request & Inference Runtime
    live_box = FancyBboxPatch((0.30, 0.45), 13.80, 4.65, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor="#FFFFFF", edgecolor=COBALT, linewidth=1.8)
    ax.add_patch(live_box)
    ax.text(0.55, 4.82, "LIVE SERVING RUNTIME (web_app.py — Starlette + Uvicorn)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=COBALT)

    _draw_box(ax, 0.55, 1.45, 2.55, 2.65, "Web Client (Browser)", "HTML5 / CSS3 / Vanilla JS\nDefault Reader View +\nResearch Mode Toggle\nWCAG 2.2 Themes", "#FFFFFF", COBALT, COBALT)
    _draw_box(ax, 3.80, 1.45, 2.75, 2.65, "Starlette REST API", "SessionMiddleware Cookie\nOwnership Auth (401/403)\nThreadpool Execution\nStrict Input Validation", COBALT_SOFT, COBALT, COBALT)

    ai_live = FancyBboxPatch((7.25, 0.72), 3.65, 3.82, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor=PAPER, edgecolor=AMBER, linewidth=1.8)
    ax.add_patch(ai_live)
    ax.text(9.075, 4.28, "Live Online Inference Engine", ha="center", va="center", fontsize=9.6, fontweight="bold", color=AMBER)
    _draw_box(ax, 7.48, 3.16, 3.20, 0.85, "Content-Based TF-IDF", "Unseen-Scaled Cosine + Priors", "#FFFFFF", SKY, INK)
    _draw_box(ax, 7.48, 2.15, 3.20, 0.85, "Live SVD + Neural Embeddings", "Ridge Folding-In • L2 Embeddings", "#FFFFFF", SKY, INK)
    _draw_box(ax, 7.48, 0.92, 3.20, 1.02, "Hybrid & Fallback Router", "CF-Support Guard (0 / 1–4 / 5+)\nStrict Estimator Attribution", AMBER_SOFT, AMBER, INK)

    _draw_box(ax, 11.45, 1.45, 2.40, 2.65, "SQLite Database", f"book_recommender.db\n{total_books:,} Books, Users,\nRatings & Reading List\nPRAGMA foreign_keys=ON", SKY_SOFT, SKY, INK)

    bi_kw = dict(arrowstyle="<|-|>", mutation_scale=13, linewidth=1.7, color=INK)
    ax.add_patch(FancyArrowPatch((3.15, 2.78), (3.75, 2.78), **bi_kw))
    ax.text(3.45, 3.12, "HTTP\nJSON", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK_SUB)

    ax.add_patch(FancyArrowPatch((6.60, 2.78), (7.20, 2.78), **bi_kw))
    ax.text(6.90, 3.12, "Live\nScore", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK_SUB)

    # Clean orthogonal bus: Starlette API <-> SQLite
    ax.plot([5.18, 5.18, 12.65, 12.65], [4.15, 4.65, 4.65, 4.15], color=SKY, linewidth=1.5)
    ax.add_patch(FancyArrowPatch((5.18, 4.40), (5.18, 4.12), arrowstyle="-|>", mutation_scale=12, linewidth=1.5, color=SKY))
    ax.add_patch(FancyArrowPatch((12.65, 4.40), (12.65, 4.12), arrowstyle="-|>", mutation_scale=12, linewidth=1.5, color=SKY))

    # Load saved artifacts downward into Live Inference Engine at startup
    ax.add_patch(FancyArrowPatch((9.15, 6.18), (9.15, 4.58), arrowstyle="-|>", mutation_scale=14, linewidth=1.8, color=AMBER))
    ax.text(9.35, 5.54, "Loaded at startup (book ID alignment verified)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=AMBER)

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "10_system_architecture.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_er_table(ax, x, y, w, title, fields, header_bg=COBALT):
    row_h = 0.34
    head_h = 0.44
    total_h = head_h + len(fields) * row_h

    frame = FancyBboxPatch((x, y), w, total_h, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor="#FFFFFF", edgecolor=INK, linewidth=1.6)
    ax.add_patch(frame)
    header = FancyBboxPatch((x, y + total_h - head_h), w, head_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=header_bg, edgecolor=INK, linewidth=1.4)
    ax.add_patch(header)
    ax.text(x + w / 2, y + total_h - head_h / 2, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF")

    for i, (key_tag, col_name, col_type) in enumerate(fields):
        ry = y + total_h - head_h - (i + 1) * row_h
        if i > 0:
            ax.plot([x, x + w], [ry + row_h, ry + row_h], color=BORDER, linewidth=0.7)
        if key_tag:
            ax.text(x + 0.14, ry + row_h / 2, key_tag, va="center", ha="left", fontsize=7.6, fontweight="bold", color=AMBER)
        ax.text(x + 0.68, ry + row_h / 2, col_name, va="center", ha="left", fontsize=8.4, fontweight="bold" if key_tag else "normal", color=INK)
        ax.text(x + w - 0.14, ry + row_h / 2, col_type, va="center", ha="right", fontsize=7.9, color=INK_SUB)

    return total_h


def generate_er_diagram() -> None:
    """Figure 11: SQLite Database Entity-Relationship (ER) Diagram."""
    fig, ax = plt.subplots(figsize=(12.8, 6.7), dpi=240)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(7.0, 7.22, "Folio SQLite Database Schema — Entity-Relationship (ER) Diagram", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)

    users_fields = [
        ("PK", "user_id", "INTEGER"),
        ("UQ", "username", "TEXT"),
        ("", "display_name", "TEXT"),
        ("", "password_hash", "TEXT"),
        ("", "favorite_genres*", "TEXT"),
        ("", "dataset_user_id", "INTEGER"),
        ("", "created_at", "TEXT"),
    ]
    books_fields = [
        ("PK", "book_id", "INTEGER"),
        ("", "goodreads_book_id", "INTEGER"),
        ("", "title", "TEXT"),
        ("", "authors", "TEXT"),
        ("", "original_publication_year", "INTEGER"),
        ("", "average_rating", "REAL"),
        ("", "ratings_count", "INTEGER"),
        ("", "primary_genre", "TEXT"),
        ("", "genres*", "TEXT"),
        ("", "top_tags", "TEXT"),
        ("", "image_url", "TEXT"),
    ]
    ratings_fields = [
        ("PK/FK", "user_id", "INTEGER"),
        ("PK/FK", "book_id", "INTEGER"),
        ("", "rating (1..5)", "REAL"),
        ("", "updated_at", "TEXT"),
    ]
    reading_fields = [
        ("PK/FK", "user_id", "INTEGER"),
        ("PK/FK", "book_id", "INTEGER"),
        ("", "status", "TEXT"),
        ("", "added_at", "TEXT"),
    ]

    _draw_er_table(ax, 0.35, 2.25, 3.65, "users", users_fields, header_bg=COBALT)
    _draw_er_table(ax, 9.75, 1.45, 3.90, "books", books_fields, header_bg=INK)
    _draw_er_table(ax, 4.95, 4.35, 3.85, "user_ratings", ratings_fields, header_bg=AMBER)
    _draw_er_table(ax, 4.95, 1.10, 3.85, "reading_list", reading_fields, header_bg="#475569")

    rel_kw = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=INK_SUB)
    ax.add_patch(FancyArrowPatch((4.00, 4.75), (4.95, 5.25), **rel_kw))
    ax.text(4.15, 5.10, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(4.74, 5.45, "N", fontsize=9.0, fontweight="bold", color=INK)

    ax.add_patch(FancyArrowPatch((9.75, 5.15), (8.80, 5.25), **rel_kw))
    ax.text(9.52, 5.42, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(8.92, 5.42, "N", fontsize=9.0, fontweight="bold", color=INK)

    ax.add_patch(FancyArrowPatch((4.00, 2.85), (4.95, 2.05), **rel_kw))
    ax.text(4.15, 2.95, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(4.74, 2.28, "N", fontsize=9.0, fontweight="bold", color=INK)

    ax.add_patch(FancyArrowPatch((9.75, 2.45), (8.80, 2.05), **rel_kw))
    ax.text(9.52, 2.62, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(8.92, 2.28, "N", fontsize=9.0, fontweight="bold", color=INK)

    ax.text(
        7.0,
        0.42,
        "PRAGMA foreign_keys = ON  |  Passwords: PBKDF2-HMAC-SHA256 (260k rounds)  |  *Pipe-separated genre lists are a deliberate lightweight denormalization",
        ha="center",
        va="center",
        fontsize=8.3,
        color=INK_SUB,
    )

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "11_database_er_diagram.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generate_logo()
    generate_data_cleaning_chart()
    generate_use_case_diagram()
    generate_architecture_diagram()
    generate_er_diagram()
    print(f"Generated 5 accurate thesis diagrams into {FIGURES_DIR}")


if __name__ == "__main__":
    main()
