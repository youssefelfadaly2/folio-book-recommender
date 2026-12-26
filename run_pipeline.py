"""
Master Pipeline Runner — executes the full thesis workflow end-to-end:
1. Preprocess Goodbooks-10k dataset & create leak-free train/test splits + EDA chart.
2. Initialize & seed SQLite database (1,400 curated iconic base books + 4 demo user personas).
3. Train & save Content-Based (Scikit-learn TF-IDF), Collaborative SVD (Scikit-learn),
   and Neural Collaborative Filtering (TensorFlow / Keras).
4. Evaluate all 5 approaches (Popularity, Content-Based, SVD, TF NCF, Hybrid) and
   generate thesis-ready figures in reports/figures/.

Usage:
    python run_pipeline.py
"""

import time
import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.data_prep import run_data_prep
from src.database import BookDatabase
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_svd import SVDCollaborativeRecommender
from src.models.collaborative_tf import NeuralCollaborativeRecommender
from src.evaluate import evaluate_all_models


def main() -> None:
    t0 = time.time()
    print("=" * 68)
    print(" AI-Based Personalized Book Recommendation System — Full Pipeline")
    print("=" * 68)

    # Step 1: Data preprocessing & EDA
    print("\n[STEP 1/5] Preprocessing dataset & generating EDA...")
    run_data_prep()

    books_df = pd.read_csv(PROCESSED_DATA_DIR / "books_clean.csv")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_ratings.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_ratings.csv")

    # Step 2: SQLite Database seeding
    print("\n[STEP 2/5] Initializing SQLite database & seeding demo profiles...")
    db = BookDatabase()
    n_seeded = db.seed_books(books_df, prune_unreferenced=False)
    db.seed_demo_users(train_df, books_df)
    print(f"  -> Seeded {n_seeded:,} books and demo accounts in {db.db_path}")

    # Step 3: Train Content-Based Filtering (Scikit-learn TF-IDF) with train-only priors for leak-free evaluation
    print("\n[STEP 3/5] Training Content-Based Filtering (Scikit-learn TF-IDF, train-only priors)...")
    cb_model = ContentBasedRecommender().fit(books_df, train_priors_df=train_df)
    cb_model.save()

    # Step 4: Train Collaborative Filtering (Scikit-learn SVD + TensorFlow NCF)
    print("\n[STEP 4/5] Training Collaborative Filtering Models (SVD + TensorFlow NCF)...")
    svd_model = SVDCollaborativeRecommender().fit(train_df)
    svd_model.save()

    tf_model = NeuralCollaborativeRecommender().fit(train_df, verbose=1)
    tf_model.save()

    # Step 5: Comprehensive Offline Evaluation + Thesis Figures
    print("\n[STEP 5/5] Evaluating all models & generating Chapter 4 charts...")
    evaluate_all_models(books_df, train_df, test_df, cb_model, svd_model, tf_model)

    elapsed = time.time() - t0
    print("\n" + "=" * 68)
    print(f" Base pipeline complete in {elapsed:.1f} seconds!")
    print(" Next step before serving an expanded DB: run 'python src/enrich_modern_books.py'")
    print(" Then launch Folio via: python web_app.py --open-browser")
    print("=" * 68)


if __name__ == "__main__":
    main()
