"""
Generate Accurate, Publication-Quality Thesis Diagrams & Brand Assets (220–300 DPI).

Produces thesis-ready figures in reports/figures/:
- 00_folio_logo.png                (Chapter 4: Name & Logo, 300 DPI)
- 08_data_cleaning_before_after.png (Chapter 5: Honest Catalog Curation Branches & Rating Split, 220 DPI)
- 09_use_case_diagram.png          (Chapter 3: UML Use Case Diagram — clean boundary & UI mode note, 240 DPI)
- 10_system_architecture.png       (Chapter 4: Base Training/Eval, Post-Eval Enrichment & Live Runtime, 240 DPI)
- 11_database_er_diagram.png       (Chapter 4/5: SQLite Entity-Relationship Diagram with FK & hash policy, 240 DPI)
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
    """Figure 00: Folio Brand Logo & Mark (300 DPI)."""
    fig, ax = plt.subplots(figsize=(7.6, 2.4), dpi=300)
    ax.set_xlim(0, 11.6)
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
    """Figure 08: Honest Book Catalog Curation Branches & Rating Interaction Filtering Funnel."""
    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    required = [
        "raw_books_count",
        "after_language_title_filter",
        "catalog_books_count",
        "cf_books_count",
        "enriched_catalog_books_count",
        "modern_bestsellers_added",
        "historical_bce_books",
        "unknown_year_books",
        "raw_ratings_count",
        "cf_ratings_count",
        "train_ratings_count",
        "test_ratings_count",
        "cf_users_count",
    ]
    missing = [k for k in required if k not in stats]
    if missing:
        raise KeyError(f"dataset_stats.json missing required fields for Figure 08: {missing}")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Honest Book Catalog Curation + explicit two branches from the 1,400 base
    n_base = int(stats["catalog_books_count"])
    n_add = int(stats["modern_bestsellers_added"])
    cat_stages = [
        "Raw Goodbooks-10k\n(books.csv)",
        "English or Unspecified\nLanguage & No Boxsets",
        "Top-Read Base\nCatalog",
        "Branch A: CF-Eligible\nSubset (>=15 Ratings)",
        f"Branch B: Serving Catalog\n({n_base:,} Base + {n_add} Added)",
    ]
    cat_counts = [
        int(stats["raw_books_count"]),
        int(stats["after_language_title_filter"]),
        n_base,
        int(stats["cf_books_count"]),
        int(stats["enriched_catalog_books_count"]),
    ]
    cat_colors = ["#94A3B8", "#64748B", SKY, COBALT, AMBER]
    y = np.arange(len(cat_stages))
    axes[0].barh(y, cat_counts, height=0.56, color=cat_colors, edgecolor=INK, linewidth=0.8)
    for yi, val in zip(y, cat_counts):
        axes[0].text(val + 180, yi, f"{val:,}", va="center", fontsize=9.2, fontweight="bold", color=INK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cat_stages, fontsize=9.0)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Books", fontsize=9.8)
    axes[0].set_title("Book Catalog Curation & Two Downstream Branches", fontsize=11.4, fontweight="bold", color=INK)
    axes[0].set_xlim(0, max(cat_counts) * 1.18)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    unk_yr = int(stats["unknown_year_books"])
    bce_yr = int(stats["historical_bce_books"])
    axes[0].text(
        0.98, 0.27,
        f"Branches A & B both derive from the {n_base:,} base\n"
        f"BCE dates preserved ({bce_yr}); missing flagged ({unk_yr})",
        transform=axes[0].transAxes,
        ha="right", va="bottom",
        fontsize=7.6, color=INK_SUB,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=BORDER),
    )

    # Right panel: Interaction Filtering & Leak-Free 80/20 Split
    n_cf_users = int(stats["cf_users_count"])
    n_cf_books = int(stats["cf_books_count"])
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
    """Figure 09: Clean UML Use Case Diagram distinguishing server auth roles from local Research Mode UI."""
    fig, ax = plt.subplots(figsize=(11.4, 8.1), dpi=240)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(-0.35, 9.85)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    boundary = FancyBboxPatch((3.5, 0.45), 9.0, 8.85, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=PAPER, edgecolor=COBALT, linewidth=2.0)
    ax.add_patch(boundary)
    ax.text(8.0, 8.98, "Folio — AI Book Recommendation System (Web UI + API + ML Engine + SQLite)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COBALT)

    # Server permission roles (Visitor -> Signed-In Reader) + client-side Examiner usage scenario
    _draw_stick_actor(ax, 1.45, 7.75, "Visitor\n(Public)")
    _draw_stick_actor(ax, 1.45, 4.70, "Signed-In\nReader")
    _draw_stick_actor(ax, 1.45, 1.65, "Examiner Scenario\n(Local UI Toggle)")

    ax.add_patch(FancyArrowPatch((1.45, 5.45), (1.45, 6.20), arrowstyle="-|>", mutation_scale=14, color=INK, linewidth=1.6))
    ax.plot([1.45, 1.45], [2.42, 3.16], color=AMBER, linewidth=1.4, linestyle="--")
    ax.text(1.56, 2.79, "UI switch\n(not auth role)", ha="left", va="center", fontsize=7.2, color=AMBER, fontweight="bold")

    use_cases = [
        (8.00, 8.20, "Register Account / Sign In / Switch Theme", "visitor"),
        (8.00, 7.30, "Search, Sort & Inspect Catalog Books", "visitor"),
        (8.00, 6.40, "Discover Similar Books (Item-to-Item) & View Benchmarks*", "visitor"),
        (8.00, 5.45, "View Personalized Hybrid Recommendations", "reader"),
        (8.00, 4.55, "Rate Books (1–5 Stars) & Manage Reading Shelf", "reader"),
        (8.00, 3.65, "Edit Favorite Genres & Sign Out", "reader"),
        (8.00, 2.75, "Explore New Genres Outside Profile", "reader"),
        (8.00, 1.75, "Compare Algorithms in UI (Research Mode)", "examiner"),
        (8.00, 0.92, "Switch Seeded Demo Profiles (if FOLIO_DEMO_MODE=1)", "examiner"),
    ]

    actor_y = {"visitor": 7.75, "reader": 4.70, "examiner": 1.65}
    line_col = {"visitor": INK_SUB, "reader": COBALT, "examiner": AMBER}

    for ux, uy, text, role in use_cases:
        oval = Ellipse((ux, uy), width=7.7, height=0.64, facecolor="#FFFFFF", edgecolor=line_col[role], linewidth=1.5)
        ax.add_patch(oval)
        ax.text(ux, uy, text, ha="center", va="center", fontsize=8.9, color=INK)
        ax.plot([1.88, ux - 3.85], [actor_y[role], uy], color=line_col[role], linewidth=1.25)

    ax.text(
        6.6,
        -0.05,
        "*Research mode is a client-side UI preference (localStorage), not a server permission tier; /api/evaluation is public and demo switching depends on FOLIO_DEMO_MODE.",
        ha="center",
        va="center",
        fontsize=7.8,
        color=INK_SUB,
    )

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "09_use_case_diagram.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, subtitle, bg, edge, title_color=INK):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor=bg, edgecolor=edge, linewidth=1.7)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", fontsize=8.0, color=INK_SUB)


def generate_architecture_diagram() -> None:
    """Figure 10: System Architecture separating Base Training/Eval, Post-Eval Enrichment, and Live Runtime."""
    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    total_books = int(stats["enriched_catalog_books_count"])
    base_books = int(stats["catalog_books_count"])
    added_books = int(stats["modern_bestsellers_added"])

    fig, ax = plt.subplots(figsize=(14.0, 8.2), dpi=240)
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 9.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(7.4, 8.65, "Folio System Architecture — Offline Pipeline, Post-Eval Enrichment & Live Runtime", ha="center", va="center", fontsize=12.8, fontweight="bold", color=INK)

    # TOP BAND: Offline Training, Evaluation & Subsequent Serving Enrichment
    off_box = FancyBboxPatch((0.30, 6.00), 14.20, 2.15, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=PAPER, edgecolor=BORDER, linewidth=1.5, linestyle="--")
    ax.add_patch(off_box)
    ax.text(0.55, 7.90, "OFFLINE TRAINING, BENCHMARKING & SERVING ENRICHMENT (run_pipeline.py -> enrich_modern_books.py)", ha="left", va="center", fontsize=8.6, fontweight="bold", color=INK_SUB)

    _draw_box(ax, 0.55, 6.24, 2.75, 1.32, "1. Base Data & Split", f"Goodbooks-10k ({base_books:,} Base)\nPer-User 80/20 Split\n1,385 CF-Eligible Titles", "#FFFFFF", SKY, INK)
    _draw_box(ax, 3.85, 6.24, 3.05, 1.32, "2. Offline Train & Eval", "TF-IDF (Train Priors) • SVD (35)\nKeras NCF (90/10 Split)\nOffline Metrics & Charts 01–06", "#FFFFFF", COBALT, COBALT)
    _draw_box(ax, 7.45, 6.24, 3.15, 1.32, "3. Post-Eval Enrichment", f"enrich_modern_books.py\n+{added_books} Contemporary ({total_books:,} DB)\nRefits Serving TF-IDF Only", AMBER_SOFT, AMBER, INK)
    _draw_box(ax, 11.15, 6.24, 3.10, 1.32, "4. Saved Artifacts", "content_based.joblib (1,497)\ncollaborative_svd.joblib (1,385)\nncf_model.keras + ncf_meta", "#FFFFFF", AMBER, INK)

    ar_off = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=INK_SUB)
    ax.add_patch(FancyArrowPatch((3.35, 6.90), (3.80, 6.90), **ar_off))
    ax.add_patch(FancyArrowPatch((6.95, 6.90), (7.40, 6.90), **ar_off))
    ax.add_patch(FancyArrowPatch((10.65, 6.90), (11.10, 6.90), **ar_off))

    # BOTTOM BAND: Live Request & Inference Runtime
    live_box = FancyBboxPatch((0.30, 0.42), 14.20, 4.72, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor="#FFFFFF", edgecolor=COBALT, linewidth=1.8)
    ax.add_patch(live_box)
    ax.text(0.55, 4.86, "LIVE SERVING RUNTIME (web_app.py — Starlette + Uvicorn on 127.0.0.1)", ha="left", va="center", fontsize=8.7, fontweight="bold", color=COBALT)

    _draw_box(ax, 0.55, 1.85, 2.55, 2.35, "Web Client (Browser)", "HTML5 / CSS3 / Vanilla JS\nReader Mode + Local\nResearch Mode Switch\nLight / Dark / Contrast", "#FFFFFF", COBALT, COBALT)
    _draw_box(ax, 0.55, 0.72, 2.55, 0.86, "HTTP Benchmark Client", "benchmark_research.py\n100 Serial GETs -> Chart 07", PAPER, INK_SUB, INK)

    _draw_box(ax, 3.85, 1.45, 2.85, 2.75, "Starlette REST API", "SessionMiddleware Cookie\nOwnership Auth (401/403)\nStrict JSON Validation\nThreadpool Execution", COBALT_SOFT, COBALT, COBALT)

    ai_live = FancyBboxPatch((7.40, 0.72), 3.70, 3.86, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor=PAPER, edgecolor=AMBER, linewidth=1.8)
    ax.add_patch(ai_live)
    ax.text(9.25, 4.32, "Live Online Inference Engine", ha="center", va="center", fontsize=9.5, fontweight="bold", color=AMBER)
    _draw_box(ax, 7.63, 3.18, 3.24, 0.86, "Content-Based TF-IDF (1,497)", "Unseen-Scaled Cosine + Catalog Priors", "#FFFFFF", SKY, INK)
    _draw_box(ax, 7.63, 2.16, 3.24, 0.86, "Live SVD + Neural Emb. (1,385)", "Ridge Folding-In • L2 Embeddings", "#FFFFFF", SKY, INK)
    _draw_box(ax, 7.63, 0.92, 3.24, 1.02, "Hybrid & Fallback Router", "CF-Support Guard (0 / 1–4 / 5+)\nStrict Estimator Attribution", AMBER_SOFT, AMBER, INK)

    _draw_box(ax, 11.75, 1.45, 2.50, 2.75, "SQLite Database", f"book_recommender.db\n{total_books:,} Books, Users,\nRatings & Reading List\nPRAGMA foreign_keys=ON", SKY_SOFT, SKY, INK)

    bi_kw = dict(arrowstyle="<|-|>", mutation_scale=13, linewidth=1.7, color=INK)
    ax.add_patch(FancyArrowPatch((3.15, 2.98), (3.80, 2.98), **bi_kw))
    ax.text(3.48, 3.30, "HTTP\nJSON", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK_SUB)

    ax.add_patch(FancyArrowPatch((3.15, 1.15), (3.80, 1.90), arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color=INK_SUB, linestyle="--"))

    ax.add_patch(FancyArrowPatch((6.75, 2.78), (7.35, 2.78), **bi_kw))
    ax.text(7.05, 3.12, "Live\nScore", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK_SUB)

    # Orthogonal bus: Starlette API <-> SQLite (separate from model artifact loading)
    ax.plot([5.28, 5.28, 13.00, 13.00], [4.24, 4.70, 4.70, 4.24], color=SKY, linewidth=1.5)
    ax.add_patch(FancyArrowPatch((5.28, 4.48), (5.28, 4.22), arrowstyle="-|>", mutation_scale=12, linewidth=1.5, color=SKY))
    ax.add_patch(FancyArrowPatch((13.00, 4.48), (13.00, 4.22), arrowstyle="-|>", mutation_scale=12, linewidth=1.5, color=SKY))
    ax.text(7.25, 4.86, "SQLite CRUD (API <-> DB)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=SKY)

    # Saved model artifacts -> Live Inference Engine (separate startup arrow)
    ax.plot([12.70, 12.70, 9.25, 9.25], [6.20, 5.56, 5.56, 4.62], color=AMBER, linewidth=1.8)
    ax.add_patch(FancyArrowPatch((9.25, 4.90), (9.25, 4.60), arrowstyle="-|>", mutation_scale=14, linewidth=1.8, color=AMBER))
    ax.text(10.95, 5.72, "Loaded at startup (content/DB book ID order verified)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER)

    # Post-Eval Enrichment -> SQLite Database upsert
    ax.plot([9.02, 9.02, 13.60, 13.60], [6.20, 5.32, 5.32, 4.24], color=SKY, linewidth=1.3, linestyle=":")
    ax.add_patch(FancyArrowPatch((13.60, 4.55), (13.60, 4.24), arrowstyle="-|>", mutation_scale=11, linewidth=1.3, color=SKY))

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
    fig, ax = plt.subplots(figsize=(13.2, 7.0), dpi=240)
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.15, 7.65)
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
        0.30,
        "PRAGMA foreign_keys = ON  |  New hashes use PBKDF2-HMAC-SHA256 (260k rounds; legacy 100k verification supported)\n*Pipe-separated genre lists are a deliberate lightweight denormalization for laptop-scale SQLite",
        ha="center",
        va="center",
        fontsize=8.3,
        color=INK_SUB,
        linespacing=1.45,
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
