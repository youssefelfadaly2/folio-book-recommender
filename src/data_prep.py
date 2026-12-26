"""
Data Cleaning, Genre Engineering, Exploratory Analysis, and Train/Test Splitting.

Steps performed:
1. Clean Goodbooks-10k books metadata (titles, authors, publication year, cover URLs).
2. Join book_tags.csv + tags.csv via goodreads_book_id, remove crowd-sourced shelf
   noise (e.g., 'to-read', 'owned'), and map tags to 16 canonical genres + top clean tags.
3. Filter user ratings into a clean, dense active-user subset for Collaborative Filtering.
4. Perform a leak-free per-user 80/20 Train/Test split (every test user appears in train).
5. Save cleaned artifacts to data/processed/ and generate EDA figure for the thesis.
"""

from collections import defaultdict
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    CANONICAL_GENRE_KEYWORDS,
    NOISE_TAG_SUBSTRINGS,
    CURATED_TOP_BOOKS,
    EXCLUDED_TITLE_SUBSTRINGS,
    MIN_USER_RATINGS,
    MAX_USERS_CF,
    MIN_BOOK_RATINGS_CF,
    TEST_RATIO,
    RANDOM_SEED,
)


def _build_tag_to_genre_lookup() -> dict[str, str]:
    """Create a fast lowercase tag -> canonical genre dictionary."""
    lookup = {}
    for genre, keywords in CANONICAL_GENRE_KEYWORDS.items():
        for kw in keywords:
            lookup[kw.lower()] = genre
    return lookup


def _is_noise_tag(tag_name: str) -> bool:
    """Return True if a crowd-sourced tag is shelf/management noise rather than content."""
    t = tag_name.strip().lower()
    if len(t) < 2 or len(t) > 35:
        return True
    if any(ch.isdigit() for ch in t) and t not in ("19th-century", "20th-century"):
        return True
    for sub in NOISE_TAG_SUBSTRINGS:
        if sub in t:
            return True
    return False


def prepare_books_metadata() -> pd.DataFrame:
    """Clean books.csv and enrich each book with canonical genres and top clean tags."""
    print("[1/4] Loading books, tags, and book_tags...")
    books = pd.read_csv(RAW_DATA_DIR / "books.csv")
    tags = pd.read_csv(RAW_DATA_DIR / "tags.csv")
    book_tags = pd.read_csv(RAW_DATA_DIR / "book_tags.csv")

    # Basic metadata cleaning
    books["title"] = (
        books["title"]
        .fillna("Unknown Title")
        .astype(str)
        .str.strip()
        .apply(lambda t: re.sub(r"\s+", " ", t))
    )
    books["authors"] = books["authors"].fillna("Unknown Author").astype(str).str.strip()

    # Keep English / international editions and remove multi-volume boxsets & study guides
    lang_series = books["language_code"].fillna("eng").astype(str).str.lower().str.strip()
    is_english = lang_series.eq("") | lang_series.str.startswith("en")
    title_lower = books["title"].str.lower()
    is_excluded = title_lower.apply(lambda t: any(sub in t for sub in EXCLUDED_TITLE_SUBSTRINGS))
    books = books[is_english & ~is_excluded].copy()
    after_filter_count = len(books)

    # Preserve genuine historical/BCE publication years (-2500..2026); mark missing/out-of-range as 0 (Unknown)
    pub_year = pd.to_numeric(books["original_publication_year"], errors="coerce")
    valid_year_mask = pub_year.notna() & (pub_year >= -2500) & (pub_year <= 2026) & (pub_year != 0)
    books["original_publication_year"] = pub_year.where(valid_year_mask, 0).astype(int)

    books["average_rating"] = pd.to_numeric(books["average_rating"], errors="coerce").fillna(3.8)
    books["ratings_count"] = pd.to_numeric(books["ratings_count"], errors="coerce").fillna(0).astype(int)

    # Upgrade Goodreads medium thumbnails (m/) to high-resolution covers (l/)
    books["image_url"] = (
        books["image_url"]
        .fillna("")
        .astype(str)
        .apply(lambda u: re.sub(r"(\d+)m/", r"\1l/", u))
    )

    # Curate the top CURATED_TOP_BOOKS most widely read iconic titles (eliminates obscure tail noise)
    books = (
        books.sort_values("ratings_count", ascending=False)
        .drop_duplicates(subset=["title"])
        .head(CURATED_TOP_BOOKS)
        .copy()
    )
    books.attrs["after_language_title_filter"] = int(after_filter_count)

    # Map tags to genres and clean topical tags
    print("[2/4] Mapping crowd-sourced tags to canonical genres & clean descriptors...")
    tags["tag_name"] = tags["tag_name"].fillna("").astype(str).str.lower().str.strip()
    tag_id_to_name = dict(zip(tags["tag_id"], tags["tag_name"]))
    tag_to_genre = _build_tag_to_genre_lookup()

    # Keep only positive tag counts and top tags per goodreads_book_id
    bt = book_tags[book_tags["count"] > 0].copy()
    bt["tag_name"] = bt["tag_id"].map(tag_id_to_name).fillna("")

    # Sort so highest-count tags appear first per book
    bt = bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])

    genre_scores_by_book: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    clean_tags_by_book: dict[int, list[str]] = defaultdict(list)

    for gid, tname, cnt in zip(bt["goodreads_book_id"], bt["tag_name"], bt["count"]):
        if not tname:
            continue
        # Direct genre keyword match
        if tname in tag_to_genre:
            genre_scores_by_book[gid][tag_to_genre[tname]] += int(cnt)
        # Clean topical descriptor (limit to top 12 per book)
        if len(clean_tags_by_book[gid]) < 12 and not _is_noise_tag(tname):
            if tname not in clean_tags_by_book[gid]:
                clean_tags_by_book[gid].append(tname)

    genres_list = []
    primary_genres = []
    top_tags_list = []

    for gid in books["goodreads_book_id"]:
        g_scores = genre_scores_by_book.get(gid, {})
        if g_scores:
            sorted_genres = sorted(g_scores.items(), key=lambda x: x[1], reverse=True)
            # Keep up to 3 top genres per book
            top_g = [g for g, _ in sorted_genres[:3]]
            genres_list.append("|".join(top_g))
            primary_genres.append(top_g[0])
        else:
            genres_list.append("General Fiction")
            primary_genres.append("General Fiction")

        top_tags_list.append(" ".join(clean_tags_by_book.get(gid, [])))

    books["genres"] = genres_list
    books["primary_genre"] = primary_genres
    books["top_tags"] = top_tags_list

    # Keep essential clean columns
    keep_cols = [
        "book_id",
        "goodreads_book_id",
        "title",
        "authors",
        "original_publication_year",
        "average_rating",
        "ratings_count",
        "primary_genre",
        "genres",
        "top_tags",
        "image_url",
    ]
    books_clean = books[keep_cols].drop_duplicates(subset=["book_id"]).sort_values("book_id").reset_index(drop=True)
    books_clean.attrs["after_language_title_filter"] = books.attrs.get("after_language_title_filter", len(books_clean))
    print(f"  -> Cleaned {len(books_clean):,} books across {books_clean['primary_genre'].nunique()} primary genres.")
    return books_clean


def prepare_ratings_and_splits(books_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Filter ratings to a high-signal active subset and create leak-free per-user 80/20 splits."""
    print("[3/4] Loading and filtering user ratings...")
    ratings_raw = pd.read_csv(RAW_DATA_DIR / "ratings.csv")
    raw_count = len(ratings_raw)
    raw_users = ratings_raw["user_id"].nunique()

    # Keep only valid books and ratings in [1, 5], drop duplicates
    valid_book_ids = set(books_clean["book_id"].values)
    ratings = ratings_raw[
        ratings_raw["book_id"].isin(valid_book_ids)
        & ratings_raw["rating"].between(1, 5)
    ].drop_duplicates(subset=["user_id", "book_id"], keep="last")

    # Filter to active users with >= MIN_USER_RATINGS
    user_counts = ratings["user_id"].value_counts()
    active_users = user_counts[user_counts >= MIN_USER_RATINGS]

    # Deterministically select top MAX_USERS_CF users (balanced rich profiles, fast CPU training)
    rng = np.random.default_rng(RANDOM_SEED)
    if len(active_users) > MAX_USERS_CF:
        # Sort by rating count descending and take a mix of very active users for dense matrix
        selected_user_ids = active_users.index[:MAX_USERS_CF].values
    else:
        selected_user_ids = active_users.index.values

    cf_ratings = ratings[ratings["user_id"].isin(selected_user_ids)].copy()

    # Keep books with at least MIN_BOOK_RATINGS_CF ratings in this subset
    book_counts = cf_ratings["book_id"].value_counts()
    valid_cf_books = book_counts[book_counts >= MIN_BOOK_RATINGS_CF].index
    cf_ratings = cf_ratings[cf_ratings["book_id"].isin(valid_cf_books)].copy()

    # Re-ensure every remaining user has at least 10 ratings so 80/20 split leaves >= 2 test ratings
    final_user_counts = cf_ratings["user_id"].value_counts()
    valid_final_users = final_user_counts[final_user_counts >= 10].index
    cf_ratings = cf_ratings[cf_ratings["user_id"].isin(valid_final_users)].reset_index(drop=True)

    # Leak-free per-user 80/20 train/test split
    print("[4/4] Performing leak-free per-user 80/20 train/test split...")
    test_indices = []
    for _, grp in cf_ratings.groupby("user_id", sort=False):
        idx = grp.index.values
        n_test = max(2, int(round(len(idx) * TEST_RATIO)))
        chosen = rng.choice(idx, size=n_test, replace=False)
        test_indices.append(chosen)

    test_idx_all = np.concatenate(test_indices)
    is_test = np.zeros(len(cf_ratings), dtype=bool)
    is_test[test_idx_all] = True

    train_df = cf_ratings[~is_test].reset_index(drop=True)
    test_df = cf_ratings[is_test].reset_index(drop=True)

    n_users = cf_ratings["user_id"].nunique()
    n_books = cf_ratings["book_id"].nunique()
    sparsity = 1.0 - (len(cf_ratings) / (n_users * n_books))

    stats = {
        "raw_books_count": 10000,
        "after_language_title_filter": int(books_clean.attrs.get("after_language_title_filter", len(books_clean))),
        "raw_ratings_count": int(raw_count),
        "raw_users_count": int(raw_users),
        "catalog_books_count": int(len(books_clean)),
        "unknown_year_books": int((books_clean["original_publication_year"] == 0).sum()),
        "historical_bce_books": int((books_clean["original_publication_year"] < 0).sum()),
        "cf_ratings_count": int(len(cf_ratings)),
        "cf_users_count": int(n_users),
        "cf_books_count": int(n_books),
        "train_ratings_count": int(len(train_df)),
        "test_ratings_count": int(len(test_df)),
        "matrix_sparsity_pct": round(sparsity * 100, 2),
        "mean_rating": round(float(cf_ratings["rating"].mean()), 3),
        "std_rating": round(float(cf_ratings["rating"].std()), 3),
    }

    print(
        f"  -> CF Subset: {len(cf_ratings):,} ratings | {n_users:,} users | {n_books:,} books "
        f"| Sparsity: {stats['matrix_sparsity_pct']}%"
    )
    print(f"  -> Train: {len(train_df):,} ratings | Test: {len(test_df):,} ratings")
    return cf_ratings, train_df, test_df, stats


def generate_eda_figure(books_clean: pd.DataFrame, cf_ratings: pd.DataFrame) -> None:
    """Create a publication-quality EDA chart (Active Subset Rating Distribution + Base Genres)."""
    from matplotlib.ticker import FuncFormatter

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5), dpi=180)

    # Panel A: Active-subset rating distribution
    rating_counts = cf_ratings["rating"].value_counts().sort_index()
    colors_a = ["#CBD5E1", "#94A3B8", "#64748B", "#2563EB", "#F59E0B"]
    bars = axes[0].bar(rating_counts.index.astype(str), rating_counts.values, color=colors_a, edgecolor="#0F172A", linewidth=0.8)
    axes[0].set_title(f"Active Subset Rating Distribution ({len(cf_ratings):,} Ratings)", fontsize=12.5, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Star Rating", fontsize=11)
    axes[0].set_ylabel("Number of Ratings", fontsize=11)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    axes[0].set_ylim(0, max(rating_counts.values) * 1.14)
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Top 12 primary genres in base curated catalog
    genre_counts = books_clean["primary_genre"].value_counts().head(12)[::-1]
    axes[1].barh(genre_counts.index, genre_counts.values, color="#2563EB", edgecolor="#0F172A", linewidth=0.7)
    axes[1].set_title(f"Top 12 Primary Genres ({len(books_clean):,} Base Goodbooks-10k Titles)", fontsize=12.5, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Number of Books", fontsize=11)
    axes[1].set_xlim(0, genre_counts.max() * 1.18)
    pad = max(3, genre_counts.max() * 0.02)
    for i, v in enumerate(genre_counts.values):
        axes[1].text(v + pad, i, f"{v:,}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = FIGURES_DIR / "01_eda_ratings_and_genres.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved EDA figure: {out_path}")


def run_data_prep() -> dict:
    """Run the full preprocessing pipeline and save cleaned CSVs + stats."""
    books_clean = prepare_books_metadata()
    cf_ratings, train_df, test_df, stats = prepare_ratings_and_splits(books_clean)

    books_clean.to_csv(PROCESSED_DATA_DIR / "books_clean.csv", index=False)
    train_df.to_csv(PROCESSED_DATA_DIR / "train_ratings.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test_ratings.csv", index=False)

    with open(REPORTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    generate_eda_figure(books_clean, cf_ratings)
    print("Data preprocessing completed successfully!")
    return stats


if __name__ == "__main__":
    run_data_prep()
