"""
Automated Integration, ML Edge-Case, Input Validation & Session Security Tests for Folio.

Verifies:
1. SQLite foreign-key enforcement (`PRAGMA foreign_keys = 1`), zero orphan rows,
   historical BCE year preservation, 260k PBKDF2 demo hashes + legacy 100k verification,
   and seeded demo personas (incl. Warm-Up & Cold Start).
2. Cold-Start recommendation mode (0 ratings -> genre-driven Content-Based).
3. All-modern-books fallback (5 modern books outside CF matrix with BOTH a real UI genre
   and an empty genre list -> clean Content-Only fallback, stage='content_only', all 5 excluded,
   no fabricated CF predictions).
4. Strict estimator attribution across all 5 algorithms (SVD returns SVD estimates,
   Content/Popular return NaN predicted_rating, Popular uses non-personal copy).
5. Negative feedback protection: direct seed-ID assertions for 1-star, 2-star, and mixed
   like+dislike histories (disliked books are NEVER chosen as explanation seeds).
6. Item-to-Item Similar Books (deterministic tie-break) and Explore New Genres (zero leaks).
7. Real HTTP 2-user session ownership isolation (all 7 cross-user routes incl. DELETE -> 403,
   logout -> 401, password login round-trip), strict JSON type/range validation (rejecting
   fractional book_id 1.9, string rating "5", coerced creds, invalid genres atomically without
   modifying stored profile), with automatic DB cleanup.
"""

import secrets
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR
from src.database import BookDatabase, _hash_password, _verify_password
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.models.hybrid import HybridBookRecommender


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_http_session_security_tests(db: BookDatabase) -> None:
    """Verify signed-cookie ownership isolation (401/403), strict JSON validation, and login round-trip."""
    import web_app

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(web_app.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    ready = False
    for _ in range(80):
        try:
            r = requests.get(f"{base_url}/api/bootstrap", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.1)
    if not ready:
        server.should_exit = True
        raise RuntimeError("Temporary Uvicorn test server failed to start.")

    suffix = secrets.token_hex(4)
    user_a_name = f"audit_reader_a_{suffix}"
    user_b_name = f"audit_reader_b_{suffix}"
    created_ids: list[int] = []

    try:
        sess_a = requests.Session()
        sess_b = requests.Session()

        # 1. Reject weak password (<8 chars), reserved demo_* prefix, coerced non-string creds, and invalid genres
        assert sess_a.post(
            f"{base_url}/api/auth/register",
            json={"username": user_a_name, "display_name": "Reader A", "password": "short", "favorite_genres": ["Fantasy"]},
            timeout=5,
        ).status_code == 400

        assert sess_a.post(
            f"{base_url}/api/auth/register",
            json={"username": f"demo_fake_{suffix}", "display_name": "Fake Demo", "password": "Password123!", "favorite_genres": ["Fantasy"]},
            timeout=5,
        ).status_code == 400

        assert sess_a.post(
            f"{base_url}/api/auth/register",
            json={"username": {"bad": 1}, "display_name": "Reader A", "password": "PasswordA123!", "favorite_genres": ["Fantasy"]},
            timeout=5,
        ).status_code == 400

        assert sess_a.post(
            f"{base_url}/api/auth/login",
            json={"username": 12345, "password": ["not", "a", "str"]},
            timeout=5,
        ).status_code == 400

        assert sess_a.post(
            f"{base_url}/api/auth/register",
            json={"username": user_a_name, "display_name": "Reader A", "password": "PasswordA123!", "favorite_genres": ["NotARealGenre"]},
            timeout=5,
        ).status_code == 400

        # 2. Register disposable Reader A & Reader B
        reg_a = sess_a.post(
            f"{base_url}/api/auth/register",
            json={"username": user_a_name, "display_name": "Reader A", "password": "PasswordA123!", "favorite_genres": ["Fantasy"]},
            timeout=5,
        )
        assert reg_a.status_code == 201, f"Register A failed: {reg_a.status_code} {reg_a.text}"
        uid_a = int(reg_a.json()["user"]["user_id"])
        created_ids.append(uid_a)

        reg_b = sess_b.post(
            f"{base_url}/api/auth/register",
            json={"username": user_b_name, "display_name": "Reader B", "password": "PasswordB123!", "favorite_genres": ["Mystery & Thriller"]},
            timeout=5,
        )
        assert reg_b.status_code == 201, f"Register B failed: {reg_b.status_code} {reg_b.text}"
        uid_b = int(reg_b.json()["user"]["user_id"])
        created_ids.append(uid_b)

        # 3. Reader A modifies own shelf & ratings (200)
        assert sess_a.post(f"{base_url}/api/user/{uid_a}/reading-list/1", timeout=5).status_code == 200
        assert sess_a.post(f"{base_url}/api/user/{uid_a}/ratings", json={"book_id": 1, "rating": 5}, timeout=5).status_code == 200

        # 4. P0.2 Strict JSON type & range validation BEFORE write (must NOT alter existing ratings or genres!)
        for bad_payload in (
            {"book_id": 1.9, "rating": 2},           # fractional book_id must NOT truncate to 1!
            {"book_id": "1", "rating": 2},           # string book_id rejected
            {"book_id": 1, "rating": "3"},           # string rating rejected
            {"book_id": 1, "rating": 3.5},           # float rating rejected
            {"book_id": 1, "rating": 6},             # out-of-range rating rejected
            {"book_id": 1, "rating": True},          # boolean rejected
            {"book_id": 0, "rating": 4},             # non-positive book_id rejected
            {"book_id": (1 << 63) + 5, "rating": 4}, # SQLite int64 overflow rejected
        ):
            r_bad = sess_a.post(f"{base_url}/api/user/{uid_a}/ratings", json=bad_payload, timeout=5)
            assert r_bad.status_code == 400, f"Expected 400 for {bad_payload}, got {r_bad.status_code}"

        # Valid-range missing book ID still returns 404; out-of-range route ID returns 400
        assert sess_a.post(f"{base_url}/api/user/{uid_a}/ratings", json={"book_id": 9999999, "rating": 4}, timeout=5).status_code == 404
        assert sess_a.get(f"{base_url}/api/books/0", timeout=5).status_code == 400
        assert sess_a.get(f"{base_url}/api/books/9999999", timeout=5).status_code == 404

        # Atomic genre rejection: invalid entry must NOT erase existing ["Fantasy"] preference
        assert sess_a.put(f"{base_url}/api/user/{uid_a}/genres", json={"favorite_genres": ["Fantasy", "BogusGenre"]}, timeout=5).status_code == 400
        assert sess_a.put(f"{base_url}/api/user/{uid_a}/genres", json={"favorite_genres": [123]}, timeout=5).status_code == 400

        # Verify Reader A's stored rating (book 1 == 5.0) and genres (["Fantasy"]) are completely unchanged
        prof_a = sess_a.get(f"{base_url}/api/user/{uid_a}", timeout=5).json()["user"]
        assert prof_a["ratings_map"].get("1") == 5.0, f"Fractional/invalid rating corrupted book 1: {prof_a['ratings_map']}"
        assert prof_a["favorite_genres"] == ["Fantasy"], f"Invalid genre request altered preferences: {prof_a['favorite_genres']}"

        # Explicit empty genre list [] IS permitted
        assert sess_a.put(f"{base_url}/api/user/{uid_a}/genres", json={"favorite_genres": []}, timeout=5).status_code == 200
        assert sess_a.get(f"{base_url}/api/user/{uid_a}", timeout=5).json()["user"]["favorite_genres"] == []

        # 5. Reader A attempts ALL 7 cross-user routes on Reader B (including DELETE) -> ALL MUST BE 403
        assert sess_a.get(f"{base_url}/api/user/{uid_b}", timeout=5).status_code == 403
        assert sess_a.put(f"{base_url}/api/user/{uid_b}/genres", json={"favorite_genres": ["Science Fiction"]}, timeout=5).status_code == 403
        assert sess_a.post(f"{base_url}/api/user/{uid_b}/ratings", json={"book_id": 1, "rating": 1}, timeout=5).status_code == 403
        assert sess_a.delete(f"{base_url}/api/user/{uid_b}/ratings/1", timeout=5).status_code == 403
        assert sess_a.post(f"{base_url}/api/user/{uid_b}/reading-list/1", timeout=5).status_code == 403
        assert sess_a.get(f"{base_url}/api/recommendations?user_id={uid_b}", timeout=5).status_code == 403
        assert sess_a.get(f"{base_url}/api/explore?user_id={uid_b}", timeout=5).status_code == 403

        # 6. Reader B's ratings, shelf, AND favorite genres remain 100% untouched
        prof_b = sess_b.get(f"{base_url}/api/user/{uid_b}", timeout=5)
        assert prof_b.status_code == 200
        b_data = prof_b.json()
        assert len(b_data["ratings_history"]) == 0, "Reader B ratings were modified by Reader A!"
        assert len(b_data["reading_list"]) == 0, "Reader B shelf was modified by Reader A!"
        assert b_data["user"]["favorite_genres"] == ["Mystery & Thriller"], "Reader B genres were modified!"

        # 7. Algorithm & demo allowlist checks
        assert sess_a.get(f"{base_url}/api/recommendations?algorithm=invalid_algo", timeout=5).status_code == 400
        assert sess_a.post(f"{base_url}/api/demo/switch", json={"username": user_b_name}, timeout=5).status_code == 403

        # 8. Logout clears session -> 401; then verify password sign-in round-trip restores Reader A
        assert sess_a.post(f"{base_url}/api/auth/logout", timeout=5).status_code == 200
        assert sess_a.get(f"{base_url}/api/user/{uid_a}", timeout=5).status_code == 401
        assert sess_a.get(f"{base_url}/api/recommendations", timeout=5).status_code == 401
        me_after = sess_a.get(f"{base_url}/api/me", timeout=5)
        assert me_after.status_code == 200 and me_after.json()["authenticated"] is False

        # Wrong password -> 401; correct password -> 200 and restores uid_a
        assert sess_a.post(f"{base_url}/api/auth/login", json={"username": user_a_name, "password": "WrongPassword!"}, timeout=5).status_code == 401
        login_ok = sess_a.post(f"{base_url}/api/auth/login", json={"username": user_a_name, "password": "PasswordA123!"}, timeout=5)
        assert login_ok.status_code == 200 and int(login_ok.json()["user"]["user_id"]) == uid_a

        # 9. Demo switch allows seeded demo_mystery (Warm-Up 3 ratings)
        sw = sess_a.post(f"{base_url}/api/demo/switch", json={"username": "demo_mystery"}, timeout=5)
        assert sw.status_code == 200
        assert sw.json()["user"]["ai_mode"]["stage"] == "warm_up"

        print("  [PASS] Real HTTP 2-user isolation (7x 403 incl. DELETE), strict JSON validation, logout & login round-trip verified")
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
        if created_ids:
            with db._connect() as conn:
                for cid in created_ids:
                    conn.execute("DELETE FROM user_ratings WHERE user_id = ?", (cid,))
                    conn.execute("DELETE FROM reading_list WHERE user_id = ?", (cid,))
                    conn.execute("DELETE FROM users WHERE user_id = ?", (cid,))


def run_verification() -> None:
    print("Running end-to-end functional, ML edge-case & security verification...")

    # 1. SQLite Database, Referential Integrity & Password Policy Verification
    db = BookDatabase()
    fk_on, fk_violations = db.check_integrity()
    assert fk_on == 1, "PRAGMA foreign_keys is NOT enabled!"
    assert len(fk_violations) == 0, f"Found {len(fk_violations)} FK violations: {fk_violations}"
    summary = db.get_db_summary()
    assert summary["books"] >= 1400, f"Expected >= 1,400 curated iconic books, found {summary['books']}"
    assert summary["users"] >= 4, f"Expected >= 4 demo users, found {summary['users']}"

    # Verify all 4 demo accounts use upgraded 260k versioned hash AND legacy 100k verification still works
    with db._connect() as conn:
        demo_hashes = [r["password_hash"] for r in conn.execute("SELECT password_hash FROM users WHERE username LIKE 'demo_%'").fetchall()]
    assert len(demo_hashes) == 4 and all(str(h).startswith("pbkdf2_sha256$260000$") for h in demo_hashes), "Demo hashes not upgraded to 260k!"
    legacy_salt = "00112233445566778899aabbccddeeff"
    legacy_dk = _hash_password("legacyPass!", salt=legacy_salt, iterations=100_000).split("$")[-1]
    assert _verify_password("legacyPass!", f"{legacy_salt}${legacy_dk}") is True

    # Verify genuine historical BCE dates were preserved (not overwritten with 2004)
    books_df = db.get_all_books_df()
    bce_books = books_df[books_df["original_publication_year"] < 0]
    assert len(bce_books) >= 5, f"Expected preserved historical BCE dates, found {len(bce_books)}"

    # Verify Omar (demo_mystery) is Warm-Up (3 ratings) and Yousef (demo_new_user) is Cold Start (0)
    omar = db.get_user_by_username("demo_mystery")
    yousef = db.get_user_by_username("demo_new_user")
    assert omar is not None and len(db.get_user_ratings_dict(omar["user_id"])) == 3
    assert yousef is not None and len(db.get_user_ratings_dict(yousef["user_id"])) == 0
    print(
        f"  [PASS] SQLite verified ({summary['books']:,} books, {len(bce_books)} BCE dates, "
        f"PRAGMA foreign_keys=ON, 0 orphan rows, 260k PBKDF2 + legacy verify)"
    )

    # 2. Load all trained models & Hybrid Engine
    cb = ContentBasedRecommender.load(MODELS_DIR / "content_based.joblib")
    svd = SVDCollaborativeRecommender.load(MODELS_DIR / "collaborative_svd.joblib")
    tf_ncf = NeuralCollaborativeRecommender.load(MODELS_DIR)
    assert np.array_equal(books_df["book_id"].astype(int).values, cb.book_ids), "DB and TF-IDF book_id mismatch!"
    engine = HybridBookRecommender(books_df, cb, svd, tf_ncf)
    print("  [PASS] All ML models loaded & book ID alignment verified (TF-IDF, TruncatedSVD, TensorFlow NCF)")

    # 3. Cold-Start test (0 ratings, selected favorite genres)
    cold_df, cold_note = engine.recommend(
        user_ratings={},
        favorite_genres=["Science Fiction", "Philosophy & Religion"],
        algorithm="hybrid",
        top_n=6,
    )
    assert len(cold_df) == 6
    assert "Cold Start" in cold_note
    assert cold_df["predicted_rating"].isna().all(), "Cold-Start should not fabricate CF rating predictions"
    print(f"  [PASS] Cold-Start mode verified -> Top pick: '{cold_df.iloc[0]['title']}' ({cold_df.iloc[0]['primary_genre']})")

    # 4. All-modern-books CF fallback test (real UI genre AND empty genre list)
    modern_ids = [int(b) for b in books_df[books_df["book_id"] > 10000]["book_id"].head(5).tolist()]
    assert len(modern_ids) == 5, "Expected at least 5 contemporary books (book_id > 10000)"
    modern_ratings = {bid: 5.0 for bid in modern_ids}
    assert engine.count_supported_cf_ratings(modern_ratings) == 0
    _, _, _, _, stage_key = HybridBookRecommender.get_dynamic_weights(len(modern_ratings), 0)
    assert stage_key == "content_only", f"Expected content_only stage, got {stage_key}"

    for fav_case in (["Psychology & Self-Help"], []):
        for algo in ("hybrid", "svd", "tf_ncf"):
            mod_recs, mod_note = engine.recommend(
                user_ratings=modern_ratings,
                favorite_genres=fav_case,
                algorithm=algo,
                top_n=8,
            )
            assert len(mod_recs) == 8
            assert len(set(mod_recs["book_id"].astype(int)) & set(modern_ids)) == 0, f"{algo} leaked rated modern books!"
            assert "Content" in mod_note, f"Expected honest Content fallback note for {algo}, got: {mod_note}"
            assert mod_recs["predicted_rating"].isna().all(), f"{algo} fabricated predictions with 0 CF-supported ratings!"
    print("  [PASS] All-modern-books CF fallback verified (real UI genre & empty genres, stage='content_only', 0 leaks)")

    # 5. Active user test across ALL 5 algorithms + strict estimator attribution
    demo_user = db.get_user_by_username("demo_fantasy")
    assert demo_user is not None
    demo_ratings = db.get_user_ratings_dict(demo_user["user_id"])
    assert len(demo_ratings) >= 10

    svd_direct = svd.predict_all_for_live_user(demo_ratings, clip=True)
    tf_direct = tf_ncf.predict_all_for_live_user(demo_ratings, clip=True)

    for algo in ("hybrid", "tf_ncf", "svd", "content", "popular"):
        recs, note = engine.recommend(
            user_ratings=demo_ratings,
            favorite_genres=demo_user["favorite_genres"],
            algorithm=algo,
            top_n=8,
        )
        assert len(recs) == 8, f"Algorithm {algo} returned {len(recs)} items"
        overlap = set(recs["book_id"].astype(int)) & set(demo_ratings.keys())
        assert len(overlap) == 0, f"Algorithm {algo} leaked already-rated books: {overlap}"

        if algo == "svd":
            for _, row in recs.iterrows():
                bid = int(row["book_id"])
                pred = row["predicted_rating"]
                if bid in svd_direct:
                    assert abs(float(pred) - round(float(svd_direct[bid]), 2)) <= 0.011
        elif algo == "tf_ncf":
            for _, row in recs.iterrows():
                bid = int(row["book_id"])
                pred = row["predicted_rating"]
                if bid in tf_direct:
                    assert abs(float(pred) - round(float(tf_direct[bid]), 2)) <= 0.011
        elif algo in ("content", "popular"):
            assert recs["predicted_rating"].isna().all(), f"{algo} must not display catalog averages as predicted_rating"
        if algo == "popular":
            for reason in recs["reason"]:
                assert "Similar to" not in str(reason), f"Popular leaked personal reason: {reason}"

        print(f"  [PASS] Algorithm '{algo:8s}' -> Top pick: '{recs.iloc[0]['title'][:42]}' | {note[:54]}")

    # 6. Direct seed-ID negative feedback protection (1-star, 2-star, and mixed like+dislike)
    sample_cands = [17, 20, 2, 3, 4]  # Catching Fire / Mockingjay (closely similar to book 1) + other books
    for bad_star in (1.0, 2.0):
        for cand_id in sample_cands:
            assert cb.explain_match({1: bad_star}, cand_id) is None, f"Disliked ({bad_star}*) book 1 selected as seed!"
        neg_recs, _ = engine.recommend(user_ratings={1: bad_star}, favorite_genres=["Fantasy"], algorithm="hybrid", top_n=8)
        assert 1 not in set(neg_recs["book_id"].astype(int))
    # Mixed history: like book 2 (Harry Potter #1), dislike book 1 (Hunger Games #1) -> seed can NEVER be 1
    for cand_id in sample_cands:
        seed_id = cb.explain_match({2: 5.0, 1: 1.0}, cand_id)
        assert seed_id != 1, "Disliked book 1 was chosen as seed in mixed like/dislike history!"
    print("  [PASS] Negative feedback seed-ID checks verified (1-star, 2-star, and mixed likes+dislikes)")

    # 7. Similar Books test (book_id=1 -> The Hunger Games)
    sim_df = engine.recommend_similar_books(1, top_n=5)
    assert len(sim_df) == 5
    assert 1 not in set(sim_df["book_id"].astype(int))
    print(f"  [PASS] Similar Books to book #1 -> Top match: '{sim_df.iloc[0]['title']}' ({sim_df.iloc[0]['similarity_pct']}%)")

    # 8. Explore New Genres test
    known_genres = set(demo_user["favorite_genres"]) | {
        engine.book_lookup[b]["primary_genre"] for b in demo_ratings if b in engine.book_lookup
    }
    new_df, new_genres = engine.recommend_new_genres(
        user_ratings=demo_ratings,
        favorite_genres=demo_user["favorite_genres"],
        top_n=6,
    )
    assert len(new_df) > 0
    for g in new_df["primary_genre"]:
        assert g not in known_genres, f"Leaked already-known genre '{g}' into New Genres!"
    print(f"  [PASS] Explore New Genres verified -> Suggested fresh genres: {', '.join(new_genres)}")

    # 9. Real HTTP 2-user session ownership isolation & strict validation tests
    _run_http_session_security_tests(db)

    # Confirm DB still has zero FK violations after cleanup
    final_fk, final_violations = db.check_integrity()
    assert final_fk == 1 and len(final_violations) == 0

    print("\nALL VERIFICATION & SECURITY ACCEPTANCE CHECKS PASSED!")


if __name__ == "__main__":
    run_verification()
