"""
Central configuration for the AI-Based Personalized Book Recommendation System.
Holds file paths, dataset URLs, genre mapping rules, and model hyperparameters.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directory Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "book_recommender.db"

MODELS_DIR = PROJECT_ROOT / "models" / "saved"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure key directories exist when imported
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Public Dataset URLs (Goodbooks-10k — official public GitHub repository)
# ---------------------------------------------------------------------------
GOODBOOKS_BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
GOODBOOKS_FILES = {
    "books.csv": f"{GOODBOOKS_BASE_URL}/books.csv",
    "ratings.csv": f"{GOODBOOKS_BASE_URL}/ratings.csv",
    "tags.csv": f"{GOODBOOKS_BASE_URL}/tags.csv",
    "book_tags.csv": f"{GOODBOOKS_BASE_URL}/book_tags.csv",
}

# ---------------------------------------------------------------------------
# Data Preprocessing & Modeling Hyperparameters
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# Active-user collaborative subset (balanced for fast CPU training & high signal)
CURATED_TOP_BOOKS = 1400
MIN_USER_RATINGS = 25
MAX_USERS_CF = 6000
MIN_BOOK_RATINGS_CF = 15
TEST_RATIO = 0.20

# Exclude multi-book boxsets, omnibus editions, study guides, and comic strips from catalog
EXCLUDED_TITLE_SUBSTRINGS = (
    "box set", "boxed set", "boxset", "#1-", "#1–", "omnibus",
    "complete series", "complete works", "complete collection",
    "trilogy", "calvin and hobbes", "coloring book", "study guide",
    "sparknotes", "collected poems", "anthology", "vol. ", "volume ",
)

# Content-Based (Scikit-learn TF-IDF)
TFIDF_MAX_FEATURES = 8000

# Collaborative Filtering (Scikit-learn TruncatedSVD)
SVD_N_COMPONENTS = 35
SVD_RIDGE_LAMBDA = 10.0

# Neural Collaborative Filtering (TensorFlow / Keras)
TF_EMBEDDING_DIM = 32
TF_EPOCHS = 10
TF_BATCH_SIZE = 1024
TF_LEARNING_RATE = 0.002

# Evaluation
RELEVANT_RATING_THRESHOLD = 4.0
EVAL_TOP_K = 10
EVAL_MAX_USERS = 400

# ---------------------------------------------------------------------------
# Canonical Genre Taxonomy & Noise Tag Filtering
# ---------------------------------------------------------------------------
# Crowd-sourced Goodreads shelf tags that do NOT describe book content
NOISE_TAG_SUBSTRINGS = (
    "to-read", "currently-reading", "favorites", "favourites", "books-i-own",
    "owned", "default", "my-books", "my-library", "library", "kindle", "ebook",
    "e-book", "audiobook", "audio", "wish-list", "wishlist", "tbr", "read-in-",
    "re-read", "reread", "abandoned", "dnf", "did-not-finish", "unfinished",
    "book-club", "bookclub", "series", "stand-alone", "standalone", "novels",
    "novel", "books", "fiction", "english", "all-time", "5-stars", "4-stars",
    "3-stars", "2-stars", "1-star", "i-own", "on-my-shelf", "shelf", "borrowed",
    "calibre", "nook", "paperback", "hardcover", "read-20", "2010", "2011",
    "2012", "2013", "2014", "2015", "2016", "2017", "2018", "2019", "2020",
    "to-buy", "want-to-read", "already-read", "have-read", "general", "misc",
    "other", "list", "top-", "best-", "award", "pulitzer", "nobel", "new-york-times",
)

# Maps raw Goodreads tags into 16 clean, human-readable canonical genres
CANONICAL_GENRE_KEYWORDS = {
    "Fantasy": [
        "fantasy", "high-fantasy", "urban-fantasy", "epic-fantasy", "magic",
        "dragons", "paranormal", "supernatural", "mythology", "fairy-tales",
    ],
    "Science Fiction": [
        "sci-fi", "science-fiction", "scifi", "dystopia", "dystopian",
        "cyberpunk", "space-opera", "time-travel", "post-apocalyptic", "aliens",
    ],
    "Mystery & Thriller": [
        "mystery", "thriller", "suspense", "crime", "detective", "noir",
        "murder-mystery", "espionage", "spy", "psychological-thriller",
    ],
    "Romance": [
        "romance", "chick-lit", "love", "contemporary-romance",
        "historical-romance", "paranormal-romance", "romantic",
    ],
    "Young Adult": [
        "young-adult", "ya", "teen", "coming-of-age", "ya-fiction",
    ],
    "Classics": [
        "classics", "classic", "classic-literature", "literature",
        "19th-century", "20th-century", "literary-fiction",
    ],
    "Historical Fiction": [
        "historical-fiction", "historical", "world-war-ii", "wwii",
        "medieval", "victorian", "ancient-history", "war",
    ],
    "Horror": [
        "horror", "gothic", "vampires", "zombies", "ghosts", "scary", "creepy",
    ],
    "Biography & Memoir": [
        "biography", "memoir", "autobiography", "biographies", "memoirs",
    ],
    "History": [
        "history", "world-history", "american-history", "military-history",
        "politics", "political",
    ],
    "Science & Tech": [
        "science", "physics", "biology", "astronomy", "technology",
        "programming", "computer-science", "mathematics", "math", "nature",
    ],
    "Psychology & Self-Help": [
        "psychology", "self-help", "personal-development", "productivity",
        "mental-health", "mindfulness", "motivation", "parenting",
    ],
    "Philosophy & Religion": [
        "philosophy", "religion", "spirituality", "theology", "ethics",
        "stoicism", "buddhism", "christianity", "islam",
    ],
    "Business & Economics": [
        "business", "economics", "finance", "leadership", "management",
        "entrepreneurship", "investing", "marketing", "money",
    ],
    "Humor & Comics": [
        "humor", "humour", "comedy", "funny", "satire", "comics",
        "graphic-novels", "graphic-novel", "manga",
    ],
    "Poetry & Arts": [
        "poetry", "poems", "art", "music", "photography", "drama", "plays",
        "architecture", "design", "film",
    ],
}

ALL_GENRES = sorted(CANONICAL_GENRE_KEYWORDS.keys())
