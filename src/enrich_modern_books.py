"""
Modern Bestsellers Catalog Enrichment (2014–2025) — Demonstrates Item Cold-Start Handling.

Goodbooks-10k was published in 2017, so iconic post-2017 titles (e.g., Atomic Habits,
The Psychology of Money, Can't Hurt Me, Project Hail Mary, The Silent Patient) are absent
from the original static CSV.

This script:
1. Appends 55 curated modern bestsellers (book_id 10001..10055) with real ISBN-13 cover URLs,
   canonical genres, and rich topical tags to books_clean.csv and SQLite.
2. Refits the Scikit-learn Content-Based TF-IDF model (models/saved/content_based.joblib)
   over the expanded catalog so these new-item Cold-Start books immediately appear in
   Search, Similar Books, Hybrid For-You recommendations, and Explore New Genres.
3. Updates the 'demo_new_user' (Yousef) persona favorite genres to include Self-Help,
   Business & Economics, Science & Tech, and Mystery & Thriller.

Note: Offline evaluation (reports/evaluation_results.json) remains strictly on the
original Goodbooks-10k benchmark so thesis Chapter 4 metrics stay 100% reproducible.
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, MODELS_DIR
from src.database import BookDatabase
from src.models.content_based import ContentBasedRecommender

# Tuple format:
# (title, authors, year, avg_rating, ratings_count, primary_genre, genres, top_tags, isbn13)
MODERN_BOOKS = [
    # --- Psychology, Habits & Self-Help ---
    (
        "Atomic Habits: An Easy & Proven Way to Build Good Habits & Break Bad Ones",
        "James Clear", 2018, 4.38, 950000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "habits productivity self-help psychology personal-development behavior-change discipline mindset success",
        "9780735211292",
    ),
    (
        "Deep Work: Rules for Focused Success in a Distracted World",
        "Cal Newport", 2016, 4.19, 265000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "productivity focus deep-work habits career concentration self-help time-management work",
        "9781455586691",
    ),
    (
        "Can't Hurt Me: Master Your Mind and Defy the Odds",
        "David Goggins", 2018, 4.37, 310000,
        "Biography & Memoir", "Biography & Memoir|Psychology & Self-Help",
        "mental-toughness discipline mindset memoir motivation self-help resilience fitness running",
        "9781544512280",
    ),
    (
        "Ikigai: The Japanese Secret to a Long and Happy Life",
        "Héctor García, Francesc Miralles", 2016, 3.85, 290000,
        "Psychology & Self-Help", "Psychology & Self-Help|Philosophy & Religion",
        "happiness purpose mindfulness japan philosophy longevity self-help habits lifestyle",
        "9780143130727",
    ),
    (
        "The 5 AM Club: Own Your Morning. Elevate Your Life.",
        "Robin Sharma", 2018, 3.74, 155000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "morning-routine habits productivity leadership self-help personal-development discipline",
        "9781443456623",
    ),
    (
        "Think Again: The Power of Knowing What You Don't Know",
        "Adam M. Grant", 2021, 4.21, 210000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics|Science & Tech",
        "psychology critical-thinking learning decision-making cognitive-bias leadership mindset",
        "9781984878106",
    ),
    (
        "The Mountain Is You: Transforming Self-Sabotage Into Self-Mastery",
        "Brianna Wiest", 2020, 4.02, 230000,
        "Psychology & Self-Help", "Psychology & Self-Help|Philosophy & Religion",
        "self-help mental-health emotional-intelligence healing personal-growth mindset habits",
        "9781949759228",
    ),
    (
        "The Courage to Be Disliked",
        "Ichiro Kishimi, Fumitake Koga", 2018, 4.07, 195000,
        "Philosophy & Religion", "Philosophy & Religion|Psychology & Self-Help",
        "psychology adlerian philosophy happiness freedom dialogue self-help mindset",
        "9781501197277",
    ),
    (
        "Surrounded by Idiots: The Four Types of Human Behavior",
        "Thomas Erikson", 2019, 3.76, 130000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "communication personality psychology behavior relationships workplace leadership",
        "9781250179944",
    ),
    (
        "Four Thousand Weeks: Time Management for Mortals",
        "Oliver Burkeman", 2021, 4.23, 175000,
        "Psychology & Self-Help", "Psychology & Self-Help|Philosophy & Religion",
        "time-management philosophy productivity mindfulness mortality priorities self-help",
        "9780374159122",
    ),
    (
        "Dopamine Nation: Finding Balance in the Age of Indulgence",
        "Anna Lembke", 2021, 4.18, 125000,
        "Psychology & Self-Help", "Psychology & Self-Help|Science & Tech",
        "neuroscience addiction dopamine psychology mental-health habits brain science",
        "9781524746728",
    ),
    (
        "The Body Keeps the Score: Brain, Mind, and Body in the Healing of Trauma",
        "Bessel van der Kolk", 2014, 4.46, 395000,
        "Psychology & Self-Help", "Psychology & Self-Help|Science & Tech",
        "psychology neuroscience trauma mental-health healing therapy medicine brain",
        "9780143127741",
    ),
    (
        "12 Rules for Life: An Antidote to Chaos",
        "Jordan B. Peterson", 2018, 3.93, 275000,
        "Psychology & Self-Help", "Psychology & Self-Help|Philosophy & Religion",
        "psychology philosophy self-help responsibility meaning ethics personal-development",
        "9780345816023",
    ),
    (
        "Ego Is the Enemy",
        "Ryan Holiday", 2016, 4.15, 180000,
        "Philosophy & Religion", "Philosophy & Religion|Psychology & Self-Help|Business & Economics",
        "stoicism philosophy leadership humility mindset self-help success discipline",
        "9781591847816",
    ),
    (
        "The Daily Stoic: 366 Meditations on Wisdom, Perseverance, and the Art of Living",
        "Ryan Holiday, Stephen Hanselman", 2016, 4.35, 165000,
        "Philosophy & Religion", "Philosophy & Religion|Psychology & Self-Help",
        "stoicism philosophy daily-habits wisdom mindfulness resilience ancient-philosophy",
        "9780735211735",
    ),
    (
        "Make Your Bed: Little Things That Can Change Your Life...And Maybe the World",
        "William H. McRaven", 2017, 4.02, 160000,
        "Psychology & Self-Help", "Psychology & Self-Help|Biography & Memoir",
        "discipline habits leadership motivation military resilience self-help",
        "9781455570249",
    ),
    (
        "Digital Minimalism: Choosing a Focused Life in a Noisy World",
        "Cal Newport", 2019, 4.08, 175000,
        "Psychology & Self-Help", "Psychology & Self-Help|Science & Tech",
        "technology focus minimalism habits productivity social-media attention digital-life",
        "9780525536512",
    ),
    (
        "Feel-Good Productivity: How to Do More of What Matters to You",
        "Ali Abdaal", 2023, 4.05, 85000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "productivity habits creativity work-life-balance psychology self-help focus",
        "9781250284419",
    ),
    (
        "Stolen Focus: Why You Can't Pay Attention—and How to Think Deeply Again",
        "Johann Hari", 2022, 4.21, 145000,
        "Psychology & Self-Help", "Psychology & Self-Help|Science & Tech",
        "attention focus technology psychology social-media neuroscience modern-life",
        "9780593138519",
    ),
    (
        "The Anxious Generation",
        "Jonathan Haidt", 2024, 4.36, 190000,
        "Psychology & Self-Help", "Psychology & Self-Help|Science & Tech",
        "psychology mental-health social-media smartphones parenting sociology technology",
        "9780593655030",
    ),
    (
        "The Creative Act: A Way of Being",
        "Rick Rubin", 2023, 4.28, 165000,
        "Poetry & Arts", "Poetry & Arts|Philosophy & Religion|Psychology & Self-Help",
        "creativity art music philosophy mindfulness inspiration creative-process",
        "9780593652886",
    ),

    # --- Finance, Money, Startups & Business ---
    (
        "The Psychology of Money: Timeless Lessons on Wealth, Greed, and Happiness",
        "Morgan Housel", 2020, 4.35, 420000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "finance investing wealth money psychology personal-finance economics habits",
        "9780857197689",
    ),
    (
        "The Almanack of Naval Ravikant: A Guide to Wealth and Happiness",
        "Eric Jorgenson", 2020, 4.44, 155000,
        "Business & Economics", "Business & Economics|Philosophy & Religion|Psychology & Self-Help",
        "wealth startups philosophy happiness investing entrepreneurship leverage mindset",
        "9781544514215",
    ),
    (
        "Never Split the Difference: Negotiating As If Your Life Depended On It",
        "Chris Voss, Tahl Raz", 2016, 4.36, 210000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "negotiation communication persuasion psychology business leadership fbi tactics",
        "9780062407801",
    ),
    (
        "The Millionaire Fastlane: Crack the Code to Wealth and Live Rich for a Lifetime",
        "M.J. DeMarco", 2011, 4.24, 92000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "entrepreneurship wealth finance money business startups financial-freedom investing",
        "9780984358106",
    ),
    (
        "$100M Offers: How to Make Offers So Good People Feel Stupid Saying No",
        "Alex Hormozi", 2021, 4.52, 85000,
        "Business & Economics", "Business & Economics",
        "marketing sales entrepreneurship business startups pricing strategy offers wealth",
        "9781737475736",
    ),
    (
        "Die With Zero: Getting All You Can from Your Money and Your Life",
        "Bill Perkins", 2020, 4.17, 110000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "personal-finance money wealth retirement life-design investing happiness",
        "9780358099765",
    ),
    (
        "Same as Ever: A Guide to What Never Changes",
        "Morgan Housel", 2023, 4.19, 95000,
        "Business & Economics", "Business & Economics|History|Psychology & Self-Help",
        "finance history human-nature decision-making psychology economics investing",
        "9780593332702",
    ),
    (
        "The Diary of a CEO: The 33 Laws of Business and Life",
        "Steven Bartlett", 2023, 4.25, 115000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "entrepreneurship business leadership marketing psychology mindset startups",
        "9780593715833",
    ),
    (
        "Build: An Unorthodox Guide to Making Things Worth Making",
        "Tony Fadell", 2022, 4.24, 68000,
        "Business & Economics", "Business & Economics|Science & Tech|Biography & Memoir",
        "product-design startups leadership technology apple engineering career business",
        "9780063046061",
    ),
    (
        "Range: Why Generalists Triumph in a Specialized World",
        "David Epstein", 2019, 4.13, 130000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help|Science & Tech",
        "learning career innovation creativity psychology science problem-solving",
        "9780735214484",
    ),
    (
        "Bad Blood: Secrets and Lies in a Silicon Valley Startup",
        "John Carreyrou", 2018, 4.44, 340000,
        "Business & Economics", "Business & Economics|History|Science & Tech",
        "startups silicon-valley journalism true-crime business technology fraud investigation",
        "9781524731656",
    ),

    # --- Science, Health, History & AI ---
    (
        "Why We Sleep: Unlocking the Power of Sleep and Dreams",
        "Matthew Walker", 2017, 4.36, 290000,
        "Science & Tech", "Science & Tech|Psychology & Self-Help",
        "sleep neuroscience health biology science medicine habits productivity brain",
        "9781501144318",
    ),
    (
        "Outlive: The Science and Art of Longevity",
        "Peter Attia, Bill Gifford", 2023, 4.35, 195000,
        "Science & Tech", "Science & Tech|Psychology & Self-Help",
        "health longevity medicine nutrition exercise biology science lifespan",
        "9780593236598",
    ),
    (
        "Breath: The New Science of a Lost Art",
        "James Nestor", 2020, 4.16, 175000,
        "Science & Tech", "Science & Tech|Psychology & Self-Help",
        "health biology breathing science medicine wellness anatomy habits",
        "9780735213616",
    ),
    (
        "21 Lessons for the 21st Century",
        "Yuval Noah Harari", 2018, 4.17, 265000,
        "History", "History|Science & Tech|Philosophy & Religion",
        "future artificial-intelligence history politics philosophy technology society",
        "9780525512172",
    ),
    (
        "Nexus: A Brief History of Information Networks from the Stone Age to AI",
        "Yuval Noah Harari", 2024, 4.15, 95000,
        "History", "History|Science & Tech|Philosophy & Religion",
        "artificial-intelligence history information technology networks society future",
        "9780593734223",
    ),

    # --- Biographies & Memoirs ---
    (
        "Educated",
        "Tara Westover", 2018, 4.47, 1450000,
        "Biography & Memoir", "Biography & Memoir|History",
        "memoir education family resilience biography coming-of-age inspiring",
        "9780399590504",
    ),
    (
        "Becoming",
        "Michelle Obama", 2018, 4.49, 1050000,
        "Biography & Memoir", "Biography & Memoir|History",
        "memoir biography politics leadership inspiring american-history women",
        "9781524763138",
    ),
    (
        "Greenlights",
        "Matthew McConaughey", 2020, 4.19, 410000,
        "Biography & Memoir", "Biography & Memoir|Humor & Comics|Philosophy & Religion",
        "memoir biography philosophy humor hollywood life-lessons storytelling",
        "9780593139134",
    ),
    (
        "Elon Musk",
        "Walter Isaacson", 2023, 4.02, 130000,
        "Biography & Memoir", "Biography & Memoir|Business & Economics|Science & Tech",
        "biography technology startups space engineering entrepreneurship innovation",
        "9781982181284",
    ),

    # --- Modern Thrillers & Mystery ---
    (
        "The Silent Patient",
        "Alex Michaelides", 2019, 4.18, 2100000,
        "Mystery & Thriller", "Mystery & Thriller|Psychology & Self-Help",
        "psychological-thriller mystery suspense twist crime detective therapy",
        "9781250301697",
    ),
    (
        "The Housemaid",
        "Freida McFadden", 2022, 4.30, 1400000,
        "Mystery & Thriller", "Mystery & Thriller",
        "thriller psychological-thriller suspense mystery domestic-noir twist fast-paced",
        "9781538742570",
    ),
    (
        "Verity",
        "Colleen Hoover", 2018, 4.34, 2400000,
        "Mystery & Thriller", "Mystery & Thriller|Romance",
        "psychological-thriller suspense mystery romance dark-secrets twist",
        "9781538724736",
    ),
    (
        "A Good Girl's Guide to Murder",
        "Holly Jackson", 2019, 4.33, 1100000,
        "Mystery & Thriller", "Mystery & Thriller|Young Adult",
        "mystery thriller young-adult crime investigation detective suspense",
        "9781984896391",
    ),
    (
        "The Thursday Murder Club",
        "Richard Osman", 2020, 3.91, 560000,
        "Mystery & Thriller", "Mystery & Thriller|Humor & Comics",
        "cozy-mystery british humor detective crime whodunit clever",
        "9781984880963",
    ),

    # --- Modern Sci-Fi, Fantasy & Contemporary Fiction ---
    (
        "Project Hail Mary",
        "Andy Weir", 2021, 4.52, 720000,
        "Science Fiction", "Science Fiction|Science & Tech",
        "sci-fi space science survival aliens physics engineering adventure humor",
        "9780593135204",
    ),
    (
        "The Midnight Library",
        "Matt Haig", 2020, 4.00, 1850000,
        "Fantasy", "Fantasy|Philosophy & Religion|Science Fiction",
        "contemporary-fantasy parallel-universes philosophy choices mental-health hope",
        "9780525559474",
    ),
    (
        "Fourth Wing",
        "Rebecca Yarros", 2023, 4.58, 1950000,
        "Fantasy", "Fantasy|Romance",
        "fantasy dragons magic romance academy action-adventure epic-fantasy",
        "9781649374042",
    ),
    (
        "Circe",
        "Madeline Miller", 2018, 4.25, 1150000,
        "Fantasy", "Fantasy|Historical Fiction|Classics",
        "greek-mythology fantasy historical-fiction magic gods literary-fiction",
        "9780316556347",
    ),
    (
        "Piranesi",
        "Susanna Clarke", 2020, 4.23, 390000,
        "Fantasy", "Fantasy|Mystery & Thriller",
        "fantasy labyrinth mystery surreal atmospheric literary-fiction magic",
        "9781635575637",
    ),
    (
        "Where the Crawdads Sing",
        "Delia Owens", 2018, 4.40, 2900000,
        "Mystery & Thriller", "Mystery & Thriller|Historical Fiction",
        "coming-of-age nature mystery literary-fiction southern-fiction drama",
        "9780735219090",
    ),
    (
        "The Seven Husbands of Evelyn Hugo",
        "Taylor Jenkins Reid", 2017, 4.43, 2700000,
        "Historical Fiction", "Historical Fiction|Romance",
        "historical-fiction hollywood glamour drama romance celebrity secrets",
        "9781501161933",
    ),
    (
        "Tomorrow, and Tomorrow, and Tomorrow",
        "Gabrielle Zevin", 2022, 4.18, 920000,
        "Classics", "Classics|Science & Tech",
        "literary-fiction video-games friendship creativity technology art drama",
        "9780593321201",
    ),
    (
        "Lessons in Chemistry",
        "Bonnie Garmus", 2022, 4.30, 1450000,
        "Historical Fiction", "Historical Fiction|Humor & Comics|Science & Tech",
        "historical-fiction science chemistry humor 1960s feminism witty",
        "9780385547345",
    ),
]


def enrich_catalog() -> int:
    books_path = PROCESSED_DATA_DIR / "books_clean.csv"
    books_df = pd.read_csv(books_path)

    # Keep only base 1..10000 first so script is idempotent on reruns
    base_df = books_df[books_df["book_id"] <= 10000].copy()
    existing_lower = set(base_df["title"].astype(str).str.lower().str.strip())

    new_rows = []
    next_book_id = 10001
    next_gid = 90000001

    for title, authors, year, avg_r, r_cnt, p_genre, genres, top_tags, isbn13 in MODERN_BOOKS:
        if title.lower().strip() in existing_lower:
            continue
        image_url = f"https://covers.openlibrary.org/b/isbn/{isbn13}-L.jpg?default=false"
        new_rows.append({
            "book_id": next_book_id,
            "goodreads_book_id": next_gid,
            "title": title,
            "authors": authors,
            "original_publication_year": int(year),
            "average_rating": float(avg_r),
            "ratings_count": int(r_cnt),
            "primary_genre": p_genre,
            "genres": genres,
            "top_tags": top_tags,
            "image_url": image_url,
        })
        next_book_id += 1
        next_gid += 1

    enriched_df = pd.concat([base_df, pd.DataFrame(new_rows)], ignore_index=True)
    enriched_df.to_csv(books_path, index=False)

    # Update SQLite database catalog & update Yousef's Cold-Start favorite genres
    db = BookDatabase()
    total_seeded = db.seed_books(enriched_df)

    yousef = db.get_user_by_username("demo_new_user")
    if yousef:
        db.update_favorite_genres(
            yousef["user_id"],
            ["Psychology & Self-Help", "Business & Economics", "Science & Tech", "Mystery & Thriller"],
        )

    # Refit Content-Based TF-IDF over all 10,055 books (fast: ~2 seconds!)
    cb_model = ContentBasedRecommender().fit(enriched_df)
    cb_model.save(MODELS_DIR / "content_based.joblib")

    print(f"Added {len(new_rows)} modern bestsellers (2014-2025). Total catalog: {total_seeded:,} books.")
    print("Refitted Content-Based TF-IDF model for instant Item Cold-Start support!")
    return len(new_rows)


if __name__ == "__main__":
    enrich_catalog()
