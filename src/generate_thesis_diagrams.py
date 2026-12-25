"""
Generate Clean, Publication-Quality Thesis Diagrams & Brand Assets (300 DPI).

Produces thesis-ready figures in reports/figures/:
- 00_folio_logo.png                (Chapter 4: Name & Logo)
- 08_data_cleaning_before_after.png (Chapter 5: Dataset Cleaning Comparison)
- 09_use_case_diagram.png          (Chapter 3: UML Use Case Diagram)
- 10_system_architecture.png       (Chapter 4: System Architecture Diagram)
- 11_database_er_diagram.png       (Chapter 4/5: SQLite Entity-Relationship Diagram)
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

# Folio Modern 2026 Color Palette
INK = "#0F172A"
INK_SUB = "#475569"
FOREST = "#2563EB"
FOREST_SOFT = "#EFF6FF"
OCHRE = "#D97706"
OCHRE_SOFT = "#FEF3C7"
SLATE = "#0EA5E9"
SLATE_SOFT = "#E0F2FE"
PAPER = "#FAFAFC"
BORDER = "#CBD5E1"


def generate_logo() -> None:
    """Figure 00: Folio Brand Logo & Mark."""
    fig, ax = plt.subplots(figsize=(6.8, 2.4), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Rounded cobalt emblem
    emblem = FancyBboxPatch((0.55, 0.72), 2.15, 2.15, boxstyle="round,pad=0.05,rounding_size=0.44", facecolor=FOREST, edgecolor="none")
    ax.add_patch(emblem)

    # Book outline inside emblem
    bx, by, bw, bh = 1.05, 1.15, 1.15, 1.32
    book = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.12", facecolor="none", edgecolor="#FFFFFF", linewidth=3.2)
    ax.add_patch(book)
    ax.plot([bx, bx + bw], [by + 0.28, by + 0.28], color="#FFFFFF", linewidth=2.8)
    ax.plot([bx + 0.22, bx + 0.54], [by + 0.96, by + 0.96], color="#FFFFFF", linewidth=2.3, solid_capstyle="round")
    ax.plot([bx + 0.22, bx + 0.54], [by + 0.72, by + 0.72], color="#FFFFFF", linewidth=2.3, solid_capstyle="round")

    # Amber bookmark ribbon
    ribbon = Polygon(
        [(bx + 0.68, by + bh), (bx + 0.96, by + bh), (bx + 0.96, by + 0.78), (bx + 0.82, by + 0.90), (bx + 0.68, by + 0.78)],
        closed=True,
        facecolor="#FBBF24",
        edgecolor="none",
    )
    ax.add_patch(ribbon)

    # Modern sans wordmark + subtitle
    ax.text(3.15, 2.04, "Folio", fontsize=44, fontweight="bold", fontfamily="sans-serif", color=INK, va="center")
    ax.text(3.20, 1.08, "AI-BASED PERSONALIZED BOOK RECOMMENDATION SYSTEM", fontsize=9.0, fontweight="bold", color=INK_SUB, va="center")

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "00_folio_logo.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def generate_data_cleaning_chart() -> None:
    """Figure 08: Real Before vs. After Data Cleaning Analysis."""
    raw_books = pd.read_csv(RAW_DATA_DIR / "books.csv")
    clean_books = pd.read_csv(PROCESSED_DATA_DIR / "books_clean.csv")
    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    # Real missing / invalid counts BEFORE cleaning vs AFTER cleaning
    raw_missing = {
        "Original Title": int(raw_books["original_title"].isna().sum()),
        "Language Code": int(raw_books["language_code"].isna().sum()),
        "ISBN / ISBN13": int(raw_books["isbn"].isna().sum()),
        "Pub. Year\n(Missing / Invalid)": int(
            raw_books["original_publication_year"].isna().sum()
            + ((raw_books["original_publication_year"] < 1400) | (raw_books["original_publication_year"] > 2026)).sum()
        ),
        "Canonical Genre\n(Unassigned)": len(raw_books),  # raw Goodbooks has no genre column!
    }
    after_missing = {
        "Original Title": 0,  # consolidated into clean title
        "Language Code": 0,   # unused noisy column dropped
        "ISBN / ISBN13": 0,   # unused sparse column dropped
        "Pub. Year\n(Missing / Invalid)": int(clean_books["original_publication_year"].isna().sum()),
        "Canonical Genre\n(Unassigned)": int(clean_books["primary_genre"].isna().sum()),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Missing / Unstructured metadata fields Before vs After
    cols = list(raw_missing.keys())
    before_vals = [raw_missing[c] for c in cols]
    after_vals = [after_missing[c] for c in cols]
    y = np.arange(len(cols))

    axes[0].barh(y + 0.18, before_vals, height=0.34, color="#C96A4B", label="Before Cleaning (Raw books.csv)")
    axes[0].barh(y - 0.18, after_vals, height=0.34, color=FOREST, label="After Cleaning (books_clean.csv)")
    for yi, bv in zip(y, before_vals):
        axes[0].text(bv + 180, yi + 0.18, f"{bv:,}", va="center", fontsize=8.8, fontweight="bold", color="#9B2C2C")
    for yi, av in zip(y, after_vals):
        axes[0].text(av + 180, yi - 0.18, f"{av}", va="center", fontsize=8.8, fontweight="bold", color=FOREST)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cols, fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Records Affected (out of 10,000 raw books)", fontsize=9.8)
    axes[0].set_title("Metadata Issues: Before vs. After Preprocessing", fontsize=11.5, fontweight="bold", color=INK)
    axes[0].set_xlim(0, 11800)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True, loc="upper right", fontsize=8.8)

    # Right panel: Rating matrix & catalog filtering funnel
    n_cf_users = stats.get("cf_users_count", 6000)
    n_cf_books = stats.get("cf_books_count", 1385)
    stages = [
        "Raw Ratings\n(53,424 users)",
        f"Curated Subset\n({n_cf_users:,} users × {n_cf_books:,} books)",
        "Training Split\n(80% per user)",
        "Held-Out Test Split\n(20% per user)",
    ]
    counts_m = [
        stats["raw_ratings_count"] / 1e6,
        stats["cf_ratings_count"] / 1e6,
        stats["train_ratings_count"] / 1e6,
        stats["test_ratings_count"] / 1e6,
    ]
    colors_r = ["#94A3B8", SLATE, FOREST, OCHRE]
    bars = axes[1].bar(stages, counts_m, width=0.55, color=colors_r, edgecolor=INK, linewidth=0.8)
    for bar, val_raw in zip(bars, [stats["raw_ratings_count"], stats["cf_ratings_count"], stats["train_ratings_count"], stats["test_ratings_count"]]):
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
    axes[1].set_ylabel("Number of User–Book Ratings (Millions)", fontsize=9.8)
    axes[1].set_title("Goodbooks-10k Interaction Filtering & 80/20 Split", fontsize=11.5, fontweight="bold", color=INK)
    axes[1].set_ylim(0, max(counts_m) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].tick_params(axis="x", labelsize=8.6)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_data_cleaning_before_after.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_stick_actor(ax, cx: float, cy: float, label: str) -> None:
    """Draw a clean UML stick-figure actor."""
    head = Circle((cx, cy + 0.52), 0.20, facecolor="#FFFFFF", edgecolor=INK, linewidth=2.0)
    ax.add_patch(head)
    ax.plot([cx, cx], [cy + 0.32, cy - 0.25], color=INK, linewidth=2.0)
    ax.plot([cx - 0.32, cx + 0.32], [cy + 0.14, cy + 0.14], color=INK, linewidth=2.0)
    ax.plot([cx, cx - 0.26], [cy - 0.25, cy - 0.72], color=INK, linewidth=2.0)
    ax.plot([cx, cx + 0.26], [cy - 0.25, cy - 0.72], color=INK, linewidth=2.0)
    ax.text(cx, cy - 1.05, label, ha="center", va="top", fontsize=9.8, fontweight="bold", color=INK)


def generate_use_case_diagram() -> None:
    """Figure 09: UML Use Case Diagram (Chapter 3)."""
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=240)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # System boundary box
    boundary = FancyBboxPatch((3.2, 0.55), 7.6, 8.15, boxstyle="round,pad=0.06,rounding_size=0.18", facecolor=PAPER, edgecolor=FOREST, linewidth=2.0)
    ax.add_patch(boundary)
    ax.text(7.0, 8.40, "Folio — AI Book Recommendation System", ha="center", va="center", fontsize=12.5, fontweight="bold", color=FOREST)

    # Actors
    _draw_stick_actor(ax, 1.3, 6.2, "Guest Reader\n(Cold Start)")
    _draw_stick_actor(ax, 1.3, 2.7, "Registered\nReader")
    _draw_stick_actor(ax, 12.6, 4.6, "AI & SQLite\nBackend")

    # Generalization arrow from Registered Reader -> Guest Reader
    gen_arrow = FancyArrowPatch((1.3, 3.65), (1.3, 4.48), arrowstyle="-|>", mutation_scale=16, color=INK, linewidth=1.6)
    ax.add_patch(gen_arrow)

    use_cases = [
        (7.0, 7.55, "Register Account & Choose Favorite Genres", True, False),
        (7.0, 6.65, "Sign In / Switch Demo Reader Profile", True, False),
        (7.0, 5.75, "Search Curated Catalog & Inspect Book Details", True, True),
        (7.0, 4.85, "View Personalized Recommendations (5 Models)", True, True),
        (7.0, 3.95, "Discover Similar Books (Item-to-Item)", True, True),
        (7.0, 3.05, "Explore New Genres (Anti-Filter-Bubble)", False, True),
        (7.0, 2.15, "Rate Books (1–5 Stars) & Save to Reading List", False, True),
        (7.0, 1.25, "Inspect Benchmarks & Switch WCAG 2.2 Theme", True, True),
    ]

    for ux, uy, text, guest_ok, reg_ok in use_cases:
        oval = Ellipse((ux, uy), width=6.4, height=0.68, facecolor="#FFFFFF", edgecolor=FOREST, linewidth=1.5)
        ax.add_patch(oval)
        ax.text(ux, uy, text, ha="center", va="center", fontsize=9.3, color=INK, fontweight="normal")

        # Left connections to actors
        if guest_ok and not reg_ok:
            ax.plot([1.72, ux - 3.2], [6.2, uy], color=INK_SUB, linewidth=1.15)
        elif reg_ok and not guest_ok:
            ax.plot([1.72, ux - 3.2], [2.7, uy], color=FOREST, linewidth=1.25)
        else:
            # Both can use it; connect Guest for upper ones and Registered for lower ones cleanly
            if uy >= 4.8:
                ax.plot([1.72, ux - 3.2], [6.2, uy], color=INK_SUB, linewidth=1.15)
            else:
                ax.plot([1.72, ux - 3.2], [2.7, uy], color=FOREST, linewidth=1.25)

        # Right connection to AI & SQLite Backend
        ax.plot([ux + 3.2, 12.15], [uy, 4.6], color=SLATE, linewidth=1.0, linestyle="--", alpha=0.75)

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "09_use_case_diagram.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, subtitle, bg, edge, title_color=INK):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor=bg, edgecolor=edge, linewidth=1.8)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.3, color=INK_SUB)


def generate_architecture_diagram() -> None:
    """Figure 10: System Architecture & Data Flow Diagram (Chapter 4)."""
    fig, ax = plt.subplots(figsize=(13.2, 6.8), dpi=240)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(7.0, 7.42, "Folio System Architecture — Layered Request & AI Inference Pipeline", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)

    with open(REPORTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open(REPORTS_DIR / "evaluation_results.json", "r", encoding="utf-8") as f:
        ev = json.load(f)
    total_books = stats.get("enriched_catalog_books_count", stats.get("catalog_books_count", 1497))
    ncf_rmse = ev.get("models", {}).get("Neural CF (TensorFlow)", {}).get("rmse", 0.8593)

    # Layer 1: Browser Frontend
    _draw_box(
        ax, 0.35, 2.20, 2.55, 2.65,
        "Web Client (Browser)",
        "HTML5 / CSS3 / Vanilla JS\n6 Views + Detail Drawer\nWCAG 2.2 Themes\n(Light / Dark / Contrast)",
        "#FFFFFF", FOREST, FOREST,
    )

    # Layer 2: Starlette REST API
    _draw_box(
        ax, 3.65, 2.20, 2.55, 2.65,
        "REST API Server",
        "Python 3.12 + Uvicorn\nStarlette ASGI App\nAuth (PBKDF2-SHA256)\nJSON Endpoints",
        FOREST_SOFT, FOREST, FOREST,
    )

    # Layer 3: Hybrid AI Engine Container
    ai_container = FancyBboxPatch((6.95, 0.55), 3.65, 5.45, boxstyle="round,pad=0.06,rounding_size=0.22", facecolor=PAPER, edgecolor=OCHRE, linewidth=2.0)
    ax.add_patch(ai_container)
    ax.text(8.775, 5.70, "Hybrid AI Recommendation Engine", ha="center", va="center", fontsize=10.2, fontweight="bold", color=OCHRE)

    _draw_box(ax, 7.22, 4.28, 3.10, 1.05, "Content-Based (TF-IDF)", "Scikit-learn 8,000 features\nCosine Sim + Popularity Avg", "#FFFFFF", SLATE, INK)
    _draw_box(ax, 7.22, 2.95, 3.10, 1.05, "Collaborative (SVD)", "Scikit-learn TruncatedSVD\n35 factors + Ridge Folding-In", "#FFFFFF", SLATE, INK)
    _draw_box(ax, 7.22, 1.62, 3.10, 1.05, "Neural CF (TensorFlow)", f"Keras GMF + MLP Network\n32-dim Embeddings ({ncf_rmse:.4f} RMSE)", "#FFFFFF", SLATE, INK)

    blender = FancyBboxPatch((7.22, 0.72), 3.10, 0.66, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor=OCHRE_SOFT, edgecolor=OCHRE, linewidth=1.5)
    ax.add_patch(blender)
    ax.text(8.77, 1.05, "Dynamic Weighting: 0 / 1–4 / 5+ Ratings\nCold-Start + New Genre Bridge", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

    # Layer 4: Persistence
    _draw_box(
        ax, 11.25, 3.70, 2.40, 1.95,
        "SQLite Database",
        f"book_recommender.db\n{total_books:,} Iconic Books,\nUsers, Ratings & Shelf",
        SLATE_SOFT, SLATE, INK,
    )
    _draw_box(
        ax, 11.25, 1.05, 2.40, 1.95,
        "Saved ML Artifacts",
        "content_based.joblib\ncollaborative_svd.joblib\nncf_model.keras",
        OCHRE_SOFT, OCHRE, OCHRE,
    )

    # Direct horizontal arrows
    arrow_kw = dict(arrowstyle="<|-|>", mutation_scale=14, linewidth=1.8, color=INK)
    ax.add_patch(FancyArrowPatch((2.95, 3.52), (3.60, 3.52), **arrow_kw))
    ax.text(3.275, 3.88, "HTTP\nJSON", ha="center", va="center", fontsize=8.0, color=INK_SUB, fontweight="bold")

    ax.add_patch(FancyArrowPatch((6.25, 3.52), (6.90, 3.52), **arrow_kw))
    ax.text(6.575, 3.88, "Score\nAPI", ha="center", va="center", fontsize=8.0, color=INK_SUB, fontweight="bold")

    # Orthogonal clean bus arrow: REST API <-> SQLite Database (routed cleanly above AI box)
    bus_y = 6.52
    ax.plot([4.92, 4.92, 12.45, 12.45], [4.95, bus_y, bus_y, 5.75], color=SLATE, linewidth=1.6)
    ax.add_patch(FancyArrowPatch((4.92, 5.20), (4.92, 4.90), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=SLATE))
    ax.add_patch(FancyArrowPatch((12.45, 5.95), (12.45, 5.68), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=SLATE))
    ax.text(8.68, 6.78, "Live SQLite Reads & Writes (Auth, Ratings, Search, Reading List)", ha="center", va="center", fontsize=8.4, color=SLATE, fontweight="bold")

    # AI Engine <-> Persistence
    ax.add_patch(FancyArrowPatch((10.65, 4.40), (11.20, 4.55), arrowstyle="<|-|>", mutation_scale=13, linewidth=1.5, color=SLATE))
    ax.add_patch(FancyArrowPatch((10.65, 2.15), (11.20, 2.10), arrowstyle="<|-", mutation_scale=13, linewidth=1.5, color=OCHRE))

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGURES_DIR / "10_system_architecture.png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _draw_er_table(ax, x, y, w, title, fields, header_bg=FOREST):
    row_h = 0.34
    head_h = 0.44
    total_h = head_h + len(fields) * row_h

    # Outer table frame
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
            ax.text(x + 0.14, ry + row_h / 2, key_tag, va="center", ha="left", fontsize=7.6, fontweight="bold", color=OCHRE)
        ax.text(x + 0.68, ry + row_h / 2, col_name, va="center", ha="left", fontsize=8.4, fontweight="bold" if key_tag else "normal", color=INK)
        ax.text(x + w - 0.14, ry + row_h / 2, col_type, va="center", ha="right", fontsize=7.9, color=INK_SUB)

    return total_h


def generate_er_diagram() -> None:
    """Figure 11: SQLite Database Entity-Relationship (ER) Diagram."""
    fig, ax = plt.subplots(figsize=(12.8, 6.6), dpi=240)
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
        ("", "favorite_genres", "TEXT"),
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
        ("", "genres", "TEXT"),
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

    _draw_er_table(ax, 0.35, 2.25, 3.65, "users", users_fields, header_bg=FOREST)
    _draw_er_table(ax, 9.75, 1.45, 3.90, "books", books_fields, header_bg=SLATE)
    _draw_er_table(ax, 4.95, 4.35, 3.85, "user_ratings", ratings_fields, header_bg=OCHRE)
    _draw_er_table(ax, 4.95, 1.10, 3.85, "reading_list", reading_fields, header_bg="#475569")

    # Relationships with cardinality labels
    rel_kw = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=INK_SUB)

    # users (1) -> (N) user_ratings
    ax.add_patch(FancyArrowPatch((4.00, 4.75), (4.95, 5.25), **rel_kw))
    ax.text(4.15, 5.10, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(4.74, 5.45, "N", fontsize=9.0, fontweight="bold", color=INK)

    # books (1) -> (N) user_ratings
    ax.add_patch(FancyArrowPatch((9.75, 5.15), (8.80, 5.25), **rel_kw))
    ax.text(9.52, 5.42, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(8.92, 5.42, "N", fontsize=9.0, fontweight="bold", color=INK)

    # users (1) -> (N) reading_list
    ax.add_patch(FancyArrowPatch((4.00, 2.85), (4.95, 2.05), **rel_kw))
    ax.text(4.15, 2.95, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(4.74, 2.28, "N", fontsize=9.0, fontweight="bold", color=INK)

    # books (1) -> (N) reading_list
    ax.add_patch(FancyArrowPatch((9.75, 2.45), (8.80, 2.05), **rel_kw))
    ax.text(9.52, 2.62, "1", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(8.92, 2.28, "N", fontsize=9.0, fontweight="bold", color=INK)

    ax.text(
        7.0,
        0.35,
        "Indexes: idx_books_title(title), idx_books_primary_genre(primary_genre), idx_ratings_user(user_id)  |  Passwords salted with PBKDF2-HMAC-SHA256",
        ha="center",
        va="center",
        fontsize=8.6,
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
    print(f"Generated 5 thesis diagrams into {FIGURES_DIR}")


if __name__ == "__main__":
    main()
