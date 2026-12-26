"""
SQLite Database Layer for the Book Recommendation System.

Stores:
- books: cleaned catalog metadata (10,000 books + genres + cover images)
- users: registered readers, secure password hashes, and Cold-Start favorite genres
- user_ratings: dynamic 1-5 star ratings that immediately personalize recommendations
- reading_list: user's saved 'Want to Read' / 'Read' bookmarks
"""

from contextlib import contextmanager
import hashlib
import hmac
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional
import pandas as pd

from src.config import DB_PATH

PBKDF2_ITERATIONS = 260_000
DEMO_USERNAMES = (
    "demo_nonfiction",
    "demo_fantasy",
    "demo_mystery",
    "demo_new_user",
)


def _hash_password(password: str, salt: Optional[str] = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Hash a password using versioned PBKDF2-HMAC-SHA256 (Python standard library)."""
    if salt is None:
        salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against versioned (or legacy) PBKDF2-HMAC-SHA256 hash."""
    parts = str(stored_hash or "").split("$")
    if len(parts) == 4 and parts[0] == "pbkdf2_sha256":
        try:
            iters = int(parts[1])
            salt = parts[2]
        except ValueError:
            return False
        candidate = _hash_password(password, salt=salt, iterations=iters)
        return hmac.compare_digest(candidate, stored_hash)
    if len(parts) == 2:
        # Backward-compatible verification for legacy 100k salt$hex hashes
        salt, expected_hex = parts
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
        return hmac.compare_digest(dk.hex(), expected_hex)
    return False


class BookDatabase:
    """Lightweight SQLite wrapper for book catalog and dynamic user profiles."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a foreign-key-enforced SQLite connection with deterministic commit/close."""
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def check_integrity(self) -> tuple[int, list]:
        """Return (foreign_keys_enabled, list_of_fk_violations)."""
        with self._connect() as conn:
            fk_on = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            violations = [dict(r) for r in conn.execute("PRAGMA foreign_key_check;").fetchall()]
        return fk_on, violations

    def init_db(self) -> None:
        """Create normalized database tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    book_id INTEGER PRIMARY KEY,
                    goodreads_book_id INTEGER,
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    original_publication_year INTEGER,
                    average_rating REAL,
                    ratings_count INTEGER,
                    primary_genre TEXT,
                    genres TEXT,
                    top_tags TEXT,
                    image_url TEXT
                );

                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    favorite_genres TEXT DEFAULT '',
                    dataset_user_id INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_ratings (
                    user_id INTEGER NOT NULL,
                    book_id INTEGER NOT NULL,
                    rating REAL NOT NULL CHECK (rating >= 1 AND rating <= 5),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, book_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (book_id) REFERENCES books(book_id)
                );

                CREATE TABLE IF NOT EXISTS reading_list (
                    user_id INTEGER NOT NULL,
                    book_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'want_to_read',
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, book_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (book_id) REFERENCES books(book_id)
                );

                CREATE INDEX IF NOT EXISTS idx_books_title ON books(title);
                CREATE INDEX IF NOT EXISTS idx_books_primary_genre ON books(primary_genre);
                CREATE INDEX IF NOT EXISTS idx_ratings_user ON user_ratings(user_id);
                """
            )

    # ------------------------------------------------------------------
    # Seeding (Books + Demo Profiles)
    # ------------------------------------------------------------------
    def seed_books(self, books_df: pd.DataFrame, prune_unreferenced: bool = False) -> int:
        """
        Upsert catalog metadata using stable primary keys (book_id) without deleting parent
        book rows that are referenced by existing user_ratings or reading_list entries.
        """
        records = [
            (
                int(r.book_id),
                int(r.goodreads_book_id),
                str(r.title),
                str(r.authors),
                int(r.original_publication_year),
                float(r.average_rating),
                int(r.ratings_count),
                str(r.primary_genre),
                str(r.genres),
                str(r.top_tags) if pd.notna(r.top_tags) else "",
                str(r.image_url) if pd.notna(r.image_url) else "",
            )
            for r in books_df.itertuples(index=False)
        ]
        keep_ids = {rec[0] for rec in records}
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO books (
                    book_id, goodreads_book_id, title, authors,
                    original_publication_year, average_rating, ratings_count,
                    primary_genre, genres, top_tags, image_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(book_id) DO UPDATE SET
                    goodreads_book_id = excluded.goodreads_book_id,
                    title = excluded.title,
                    authors = excluded.authors,
                    original_publication_year = excluded.original_publication_year,
                    average_rating = excluded.average_rating,
                    ratings_count = excluded.ratings_count,
                    primary_genre = excluded.primary_genre,
                    genres = excluded.genres,
                    top_tags = excluded.top_tags,
                    image_url = excluded.image_url
                """,
                records,
            )
            if prune_unreferenced and keep_ids:
                existing_ids = {r[0] for r in conn.execute("SELECT book_id FROM books").fetchall()}
                stale_ids = existing_ids - keep_ids
                for stale_id in stale_ids:
                    referenced = conn.execute(
                        """
                        SELECT 1 FROM user_ratings WHERE book_id = ?
                        UNION ALL
                        SELECT 1 FROM reading_list WHERE book_id = ?
                        LIMIT 1
                        """,
                        (stale_id, stale_id),
                    ).fetchone()
                    if not referenced:
                        conn.execute("DELETE FROM books WHERE book_id = ?", (stale_id,))
        return len(records)

    def get_book_by_id(self, book_id: int) -> Optional[dict]:
        """Return a single book record by book_id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
        return dict(row) if row else None

    def reset_demo_users_with_curated_profiles(self, books_df: pd.DataFrame) -> None:
        """
        Seed or refresh 4 recognizable modern demo personas using iconic books in the catalog:
        - demo_nonfiction (Laila): Growth, Finance & Science (20 iconic ratings -> Full AI Hybrid)
        - demo_fantasy    (Sarah): Modern Fiction, Fantasy & Sci-Fi (20 iconic ratings -> Full AI Hybrid)
        - demo_mystery    (Omar):  Modern Thrillers & Mystery (20 iconic ratings -> Full AI Hybrid)
        - demo_new_user   (Yousef): Brand-new reader (0 ratings -> Cold-Start Demo)
        """
        now = datetime.now(timezone.utc).isoformat()
        title_lookup = [
            (int(r.book_id), str(r.title).lower(), str(r.primary_genre), int(r.ratings_count))
            for r in books_df.itertuples(index=False)
        ]

        def _find_books_by_keywords(keywords: list[str], fallback_genres: set[str], target_n: int = 20) -> list[int]:
            picked: list[int] = []
            seen: set[int] = set()
            for kw in keywords:
                kw_l = kw.lower()
                for bid, tl, _, _ in sorted(title_lookup, key=lambda x: -x[3]):
                    if bid not in seen and kw_l in tl:
                        picked.append(bid)
                        seen.add(bid)
                        break
            if len(picked) < target_n:
                for bid, _, pg, _ in sorted(title_lookup, key=lambda x: -x[3]):
                    if bid not in seen and pg in fallback_genres and bid <= 10000:
                        picked.append(bid)
                        seen.add(bid)
                        if len(picked) >= target_n:
                            break
            return picked[:target_n]

        curated_specs = [
            (
                "demo_nonfiction",
                "Laila (Growth, Finance & Science)",
                ["Psychology & Self-Help", "Business & Economics", "Science & Tech"],
                [
                    ("sapiens", 5.0), ("thinking, fast and slow", 5.0), ("rich dad, poor dad", 5.0),
                    ("the power of habit", 5.0), ("how to win friends", 5.0), ("the 7 habits", 5.0),
                    ("steve jobs", 5.0), ("zero to one", 5.0), ("shoe dog", 5.0),
                    ("man's search for meaning", 5.0), ("outliers", 4.0), ("freakonomics", 4.0),
                    ("the lean startup", 4.0), ("quiet:", 4.0), ("mindset:", 4.0),
                    ("blink:", 4.0), ("the tipping point", 4.0), ("good to great", 4.0),
                    ("twilight", 1.0), ("fifty shades of grey", 2.0),  # explicit dislikes to test negative feedback
                ],
                {"Psychology & Self-Help", "Business & Economics", "Science & Tech", "Biography & Memoir"},
                20,
            ),
            (
                "demo_fantasy",
                "Sarah (Modern Fiction & Sci-Fi)",
                ["Fantasy", "Science Fiction", "Young Adult"],
                [
                    ("harry potter and the sorcerer", 5.0), ("the hunger games", 5.0), ("dune", 5.0),
                    ("the martian", 5.0), ("ready player one", 5.0), ("ender's game", 5.0),
                    ("the name of the wind", 5.0), ("a game of thrones", 5.0), ("the fault in our stars", 4.0),
                    ("the alchemist", 5.0), ("1984", 5.0), ("catching fire", 5.0), ("the hobbit", 5.0),
                    ("divergent", 4.0), ("the lightning thief", 4.0), ("the maze runner", 4.0),
                    ("the final empire", 5.0), ("the hitchhiker's guide", 4.0), ("the giver", 4.0), ("fahrenheit 451", 4.0),
                ],
                {"Fantasy", "Science Fiction", "Young Adult"},
                20,
            ),
            (
                "demo_mystery",
                "Omar (Warm-Up — Thrillers & Mystery)",
                ["Mystery & Thriller", "Historical Fiction"],
                [
                    ("gone girl", 5.0), ("the da vinci code", 5.0), ("the girl with the dragon tattoo", 4.0),
                ],
                {"Mystery & Thriller"},
                3,  # Warm-Up stage (1-4 ratings) so all 3 stages are demo-ready!
            ),
        ]

        with self._connect() as conn:
            for username, display_name, fav_genres, kw_ratings, fb_genres, target_n in curated_specs:
                row = conn.execute("SELECT user_id, password_hash FROM users WHERE username = ?", (username,)).fetchone()
                if row:
                    uid = row["user_id"]
                    pw_hash = row["password_hash"]
                    if not str(pw_hash).startswith("pbkdf2_sha256$"):
                        pw_hash = _hash_password("demo123")
                    conn.execute(
                        "UPDATE users SET display_name = ?, password_hash = ?, favorite_genres = ?, dataset_user_id = NULL WHERE user_id = ?",
                        (display_name, pw_hash, "|".join(fav_genres), uid),
                    )
                    conn.execute("DELETE FROM user_ratings WHERE user_id = ?", (uid,))
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO users (username, display_name, password_hash, favorite_genres, dataset_user_id, created_at)
                        VALUES (?, ?, ?, ?, NULL, ?)
                        """,
                        (username, display_name, _hash_password("demo123"), "|".join(fav_genres), now),
                    )
                    uid = cur.lastrowid

                rating_records = []
                seen_bids: set[int] = set()
                for kw, star_val in kw_ratings:
                    kw_l = kw.lower()
                    for bid, tl, _, _ in sorted(title_lookup, key=lambda x: -x[3]):
                        if bid not in seen_bids and kw_l in tl:
                            seen_bids.add(bid)
                            rating_records.append((uid, bid, float(star_val), now))
                            break
                if len(rating_records) < target_n:
                    extra_bids = _find_books_by_keywords([], fb_genres, target_n=target_n)
                    for bid in extra_bids:
                        if bid not in seen_bids:
                            seen_bids.add(bid)
                            rating_records.append((uid, bid, 4.0, now))
                        if len(rating_records) >= target_n:
                            break

                conn.executemany(
                    "INSERT OR REPLACE INTO user_ratings (user_id, book_id, rating, updated_at) VALUES (?, ?, ?, ?)",
                    rating_records[:target_n],
                )

            # Cold-start reader (Yousef — 0 ratings)
            cold_row = conn.execute("SELECT user_id, password_hash FROM users WHERE username = 'demo_new_user'").fetchone()
            cold_genres = "Psychology & Self-Help|Business & Economics|Science & Tech|Mystery & Thriller"
            if cold_row:
                cold_hash = cold_row["password_hash"]
                if not str(cold_hash).startswith("pbkdf2_sha256$"):
                    cold_hash = _hash_password("demo123")
                conn.execute(
                    "UPDATE users SET display_name = ?, password_hash = ?, favorite_genres = ?, dataset_user_id = NULL WHERE user_id = ?",
                    ("Yousef (New Reader — Cold Start)", cold_hash, cold_genres, cold_row["user_id"]),
                )
                conn.execute("DELETE FROM user_ratings WHERE user_id = ?", (cold_row["user_id"],))
            else:
                conn.execute(
                    """
                    INSERT INTO users (username, display_name, password_hash, favorite_genres, dataset_user_id, created_at)
                    VALUES (?, ?, ?, ?, NULL, ?)
                    """,
                    ("demo_new_user", "Yousef (New Reader — Cold Start)", _hash_password("demo123"), cold_genres, now),
                )

    def seed_demo_users(self, train_ratings_df: pd.DataFrame, books_df: pd.DataFrame) -> None:
        """
        Seed realistic demo reader accounts for thesis demonstration:
        - 3 experienced readers (with real rating history for Collaborative & Hybrid demo)
        - 1 brand-new reader (0 ratings, favorite genres only -> Cold Start demo)
        """
        now = datetime.now(timezone.utc).isoformat()
        book_genre_map = dict(zip(books_df["book_id"], books_df["primary_genre"]))

        # Merge ratings with primary genre to find clean representative real readers
        merged = train_ratings_df.copy()
        merged["primary_genre"] = merged["book_id"].map(book_genre_map)

        def _pick_representative_user(target_genres: set[str], used_ids: set[int]) -> Optional[int]:
            high = merged[(merged["rating"] >= 4) & (merged["primary_genre"].isin(target_genres))]
            counts = high["user_id"].value_counts()
            for uid, cnt in counts.items():
                if int(uid) not in used_ids and 15 <= cnt <= 80:
                    return int(uid)
            for uid in counts.index:
                if int(uid) not in used_ids:
                    return int(uid)
            return None

        used_dataset_uids: set[int] = set()
        personas = [
            ("demo_fantasy", "Sarah (Fantasy & Sci-Fi Reader)", {"Fantasy", "Science Fiction"}, ["Fantasy", "Science Fiction"]),
            ("demo_mystery", "Omar (Mystery & Thriller Fan)", {"Mystery & Thriller", "Horror"}, ["Mystery & Thriller", "Historical Fiction"]),
            ("demo_nonfiction", "Laila (Psychology & Science Reader)", {"Psychology & Self-Help", "Science & Tech", "History", "Biography & Memoir"}, ["Psychology & Self-Help", "Science & Tech", "History"]),
        ]

        with self._connect() as conn:
            for username, display_name, target_genres, fav_genres in personas:
                existing = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
                if existing:
                    continue

                ds_uid = _pick_representative_user(target_genres, used_dataset_uids)
                if ds_uid is not None:
                    used_dataset_uids.add(ds_uid)

                cur = conn.execute(
                    """
                    INSERT INTO users (username, display_name, password_hash, favorite_genres, dataset_user_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (username, display_name, _hash_password("demo123"), "|".join(fav_genres), ds_uid, now),
                )
                new_uid = cur.lastrowid

                if ds_uid is not None:
                    user_rows = train_ratings_df[train_ratings_df["user_id"] == ds_uid].head(35)
                    rating_records = [
                        (new_uid, int(r.book_id), float(r.rating), now)
                        for r in user_rows.itertuples(index=False)
                    ]
                    conn.executemany(
                        "INSERT OR REPLACE INTO user_ratings (user_id, book_id, rating, updated_at) VALUES (?, ?, ?, ?)",
                        rating_records,
                    )

            # Cold-start demo user (0 ratings, favorite genres set)
            existing_cold = conn.execute("SELECT user_id FROM users WHERE username = 'demo_new_user'").fetchone()
            if not existing_cold:
                conn.execute(
                    """
                    INSERT INTO users (username, display_name, password_hash, favorite_genres, dataset_user_id, created_at)
                    VALUES (?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        "demo_new_user",
                        "Yousef (New Reader — Cold Start Demo)",
                        _hash_password("demo123"),
                        "Science Fiction|Philosophy & Religion|Psychology & Self-Help",
                        now,
                    ),
                )

    # ------------------------------------------------------------------
    # User Authentication & Profile Management
    # ------------------------------------------------------------------
    def register_user(self, username: str, display_name: str, password: str, favorite_genres: list[str]) -> tuple[bool, str, Optional[dict]]:
        """Register a new reader account with selected Cold-Start favorite genres."""
        username = username.strip().lower()
        display_name = display_name.strip() or username
        if len(username) < 3 or len(username) > 40:
            return False, "Username must be between 3 and 40 characters.", None
        if username.startswith("demo_") or username in DEMO_USERNAMES:
            return False, "Usernames starting with 'demo_' are reserved for demo profiles.", None
        if len(password) < 8:
            return False, "Password must be at least 8 characters.", None

        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (username, display_name, password_hash, favorite_genres, dataset_user_id, created_at)
                    VALUES (?, ?, ?, ?, NULL, ?)
                    """,
                    (username, display_name, _hash_password(password), "|".join(favorite_genres), now),
                )
                uid = cur.lastrowid
            return True, "Account created successfully!", self.get_user_by_id(uid)
        except sqlite3.IntegrityError:
            return False, "This username is already taken. Please choose another.", None

    def authenticate_user(self, username: str, password: str) -> Optional[dict]:
        """Validate login credentials and return user profile dict if valid."""
        username = username.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row and _verify_password(password, row["password_hash"]):
            return self._row_to_user_dict(row)
        return None

    def get_user_by_id(self, user_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_user_dict(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
        return self._row_to_user_dict(row) if row else None

    def list_demo_users(self) -> list[dict]:
        """Return ONLY the explicitly seeded demo accounts in fixed presentation order."""
        placeholders = ",".join("?" for _ in DEMO_USERNAMES)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM users WHERE username IN ({placeholders})",
                DEMO_USERNAMES,
            ).fetchall()
        by_name = {r["username"]: self._row_to_user_dict(r) for r in rows}
        return [by_name[name] for name in DEMO_USERNAMES if name in by_name]

    @staticmethod
    def _row_to_user_dict(row: sqlite3.Row) -> dict:
        favs = [g for g in (row["favorite_genres"] or "").split("|") if g]
        return {
            "user_id": row["user_id"],
            "username": row["username"],
            "display_name": row["display_name"],
            "favorite_genres": favs,
            "dataset_user_id": row["dataset_user_id"],
            "created_at": row["created_at"],
        }

    def update_favorite_genres(self, user_id: int, genres: list[str]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET favorite_genres = ? WHERE user_id = ?",
                ("|".join(genres), user_id),
            )

    # ------------------------------------------------------------------
    # Dynamic Ratings & Reading List
    # ------------------------------------------------------------------
    def add_or_update_rating(self, user_id: int, book_id: int, rating: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_ratings (user_id, book_id, rating, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, book_id) DO UPDATE SET
                    rating = excluded.rating,
                    updated_at = excluded.updated_at
                """,
                (int(user_id), int(book_id), float(rating), now),
            )

    def delete_rating(self, user_id: int, book_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM user_ratings WHERE user_id = ? AND book_id = ?",
                (int(user_id), int(book_id)),
            )

    def get_user_ratings_dict(self, user_id: int) -> dict[int, float]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT book_id, rating FROM user_ratings WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
        return {int(r["book_id"]): float(r["rating"]) for r in rows}

    def get_user_ratings_df(self, user_id: int) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT r.book_id, r.rating, r.updated_at,
                       b.title, b.authors, b.primary_genre, b.genres,
                       b.original_publication_year, b.average_rating, b.image_url
                FROM user_ratings r
                JOIN books b ON r.book_id = b.book_id
                WHERE r.user_id = ?
                ORDER BY r.updated_at DESC
                """,
                conn,
                params=(int(user_id),),
            )
        return df

    def toggle_reading_list(self, user_id: int, book_id: int) -> bool:
        """Atomically remove book from reading list if present, or insert if absent. Returns True if now saved."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM reading_list WHERE user_id = ? AND book_id = ?",
                (int(user_id), int(book_id)),
            )
            if cur.rowcount > 0:
                return False
            conn.execute(
                "INSERT INTO reading_list (user_id, book_id, status, added_at) VALUES (?, ?, 'want_to_read', ?)",
                (int(user_id), int(book_id), now),
            )
            return True

    def get_reading_list_ids(self, user_id: int) -> set[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT book_id FROM reading_list WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
        return {int(r["book_id"]) for r in rows}

    def get_reading_list_df(self, user_id: int) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT rl.book_id, rl.added_at, b.title, b.authors,
                       b.primary_genre, b.genres, b.average_rating,
                       b.original_publication_year, b.image_url
                FROM reading_list rl
                JOIN books b ON rl.book_id = b.book_id
                WHERE rl.user_id = ?
                ORDER BY rl.added_at DESC
                """,
                conn,
                params=(int(user_id),),
            )

    # ------------------------------------------------------------------
    # Book Catalog Queries
    # ------------------------------------------------------------------
    def get_all_books_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM books ORDER BY book_id", conn)

    def search_books(
        self,
        query: str = "",
        genre: Optional[str] = None,
        sort: str = "popular",
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[pd.DataFrame, bool, int]:
        """
        Search catalog books with sorting and real pagination.
        Returns (page_df, has_more, total_matches).
        """
        where_sql = "WHERE 1=1"
        params: list = []
        if query and query.strip():
            q = f"%{query.strip()}%"
            where_sql += " AND (title LIKE ? OR authors LIKE ? OR top_tags LIKE ?)"
            params.extend([q, q, q])
        if genre and genre != "All Genres":
            where_sql += " AND genres LIKE ?"
            params.append(f"%{genre}%")

        order_map = {
            "popular": "ratings_count DESC, book_id ASC",
            "rating": "average_rating DESC, ratings_count DESC, book_id ASC",
            "newest": "original_publication_year DESC, ratings_count DESC, book_id ASC",
        }
        order_clause = order_map.get(sort, order_map["popular"])

        with self._connect() as conn:
            total_matches = int(
                conn.execute(f"SELECT COUNT(*) FROM books {where_sql}", params).fetchone()[0]
            )
            page_sql = f"SELECT * FROM books {where_sql} ORDER BY {order_clause} LIMIT ? OFFSET ?"
            df = pd.read_sql_query(page_sql, conn, params=params + [int(limit) + 1, int(offset)])

        has_more = len(df) > int(limit)
        if has_more:
            df = df.iloc[: int(limit)].copy()
        return df, has_more, total_matches

    def get_db_summary(self) -> dict:
        with self._connect() as conn:
            n_books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
            n_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            n_ratings = conn.execute("SELECT COUNT(*) FROM user_ratings").fetchone()[0]
        return {"books": n_books, "users": n_users, "user_ratings": n_ratings}
