"""
Contemporary Bestsellers Catalog Enrichment (1998–2024) — Demonstrates Item Cold-Start Handling.

Goodbooks-10k was published in 2017, so iconic post-2017 titles (e.g., Atomic Habits,
The Psychology of Money, Can't Hurt Me, Project Hail Mary, The Silent Patient) are absent
from the original static CSV.

This script:
1. Appends 97 curated contemporary bestsellers (book_id 10001..10097, spanning 1998–2024)
   with real ISBN-13 cover URLs, canonical genres, and rich topical tags to books_clean.csv and SQLite.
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

    # --- Additional Iconic Contemporary Bestsellers (1998–2024) Across Every Genre ---
    (
        "The Let Them Theory: A Life-Changing Tool That Millions of People Can't Stop Talking About",
        "Mel Robbins", 2024, 4.25, 240000,
        "Psychology & Self-Help", "Psychology & Self-Help",
        "self-help mindset relationships boundaries happiness psychology personal-growth habits",
        "9781401971366",
    ),
    (
        "Hidden Potential: The Science of Achieving Greater Things",
        "Adam M. Grant", 2023, 4.18, 125000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "psychology learning growth talent education potential leadership mindset",
        "9780593653142",
    ),
    (
        "Slow Productivity: The Lost Art of Accomplishment Without Burnout",
        "Cal Newport", 2024, 4.08, 95000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "productivity focus work-life-balance habits deep-work burnout career",
        "9780593544853",
    ),
    (
        "Clear Thinking: Turning Ordinary Moments into Extraordinary Results",
        "Shane Parrish", 2023, 4.22, 92000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics|Philosophy & Religion",
        "decision-making critical-thinking mental-models psychology leadership clarity",
        "9780593086117",
    ),
    (
        "Grit: The Power of Passion and Perseverance",
        "Angela Duckworth", 2016, 4.08, 340000,
        "Psychology & Self-Help", "Psychology & Self-Help|Business & Economics",
        "psychology perseverance discipline achievement habits education mindset success",
        "9781501111105",
    ),
    (
        "Essentialism: The Disciplined Pursuit of Less",
        "Greg McKeown", 2014, 4.06, 225000,
        "Business & Economics", "Business & Economics|Psychology & Self-Help",
        "productivity minimalism priorities focus leadership time-management strategy",
        "9780804137386",
    ),
    (
        "The Subtle Art of Not Giving a F*ck",
        "Mark Manson", 2016, 3.90, 1250000,
        "Psychology & Self-Help", "Psychology & Self-Help|Philosophy & Religion",
        "self-help philosophy mindset honesty resilience happiness psychology modern-life",
        "9780062457714",
    ),
    (
        "The 48 Laws of Power",
        "Robert Greene", 1998, 4.16, 480000,
        "Business & Economics", "Business & Economics|History|Psychology & Self-Help",
        "strategy power psychology history leadership influence human-nature",
        "9780140280197",
    ),
    (
        "Hooked: How to Build Habit-Forming Products",
        "Nir Eyal", 2014, 4.13, 120000,
        "Business & Economics", "Business & Economics|Science & Tech|Psychology & Self-Help",
        "product-design technology startups psychology behavior ux design marketing",
        "9781591847786",
    ),
    (
        "Designing Data-Intensive Applications",
        "Martin Kleppmann", 2017, 4.71, 65000,
        "Science & Tech", "Science & Tech",
        "computer-science software-engineering distributed-systems databases architecture programming",
        "9781449373320",
    ),
    (
        "Clean Code: A Handbook of Agile Software Craftsmanship",
        "Robert C. Martin", 2008, 4.39, 95000,
        "Science & Tech", "Science & Tech",
        "programming software-engineering computer-science architecture coding best-practices",
        "9780132350884",
    ),
    (
        "The Coming Wave: Technology, Power, and the Twenty-First Century's Greatest Dilemma",
        "Mustafa Suleyman", 2023, 4.15, 78000,
        "Science & Tech", "Science & Tech|Business & Economics|History",
        "artificial-intelligence technology future policy machine-learning biotech society",
        "9780593593950",
    ),
    (
        "Chip War: The Fight for the World's Most Critical Technology",
        "Chris Miller", 2022, 4.42, 110000,
        "Science & Tech", "Science & Tech|History|Business & Economics",
        "semiconductors technology geopolitics hardware history computing engineering",
        "9781982172008",
    ),
    (
        "Life 3.0: Being Human in the Age of Artificial Intelligence",
        "Max Tegmark", 2017, 4.02, 115000,
        "Science & Tech", "Science & Tech|Philosophy & Religion",
        "artificial-intelligence future physics machine-learning ethics technology science",
        "9781101946596",
    ),
    (
        "Astrophysics for People in a Hurry",
        "Neil deGrasse Tyson", 2017, 4.09, 360000,
        "Science & Tech", "Science & Tech",
        "astronomy physics space universe science cosmology popular-science",
        "9780393609394",
    ),
    (
        "Brief Answers to the Big Questions",
        "Stephen Hawking", 2018, 4.30, 185000,
        "Science & Tech", "Science & Tech|Philosophy & Religion",
        "physics cosmology universe space artificial-intelligence science future",
        "9781984819192",
    ),
    (
        "Homo Deus: A Brief History of Tomorrow",
        "Yuval Noah Harari", 2015, 4.21, 410000,
        "History", "History|Science & Tech|Philosophy & Religion",
        "future artificial-intelligence history humanity technology evolution society",
        "9780062464316",
    ),
    (
        "Prisoners of Geography: Ten Maps That Tell You Everything You Need to Know About Global Politics",
        "Tim Marshall", 2015, 4.24, 215000,
        "History", "History|Business & Economics",
        "geopolitics history geography politics world-affairs international-relations",
        "9781501121463",
    ),
    (
        "The Silk Roads: A New History of the World",
        "Peter Frankopan", 2015, 4.18, 165000,
        "History", "History|Business & Economics",
        "world-history trade empires civilizations politics asia europe economics",
        "9781101946329",
    ),
    (
        "Spare",
        "Prince Harry", 2023, 3.87, 520000,
        "Biography & Memoir", "Biography & Memoir|History",
        "memoir biography royal-family british family personal-story celebrity",
        "9780593593806",
    ),
    (
        "I'm Glad My Mom Died",
        "Jennette McCurdy", 2022, 4.46, 1350000,
        "Biography & Memoir", "Biography & Memoir|Humor & Comics",
        "memoir family comedy hollywood resilience healing autobiography",
        "9781982185824",
    ),
    (
        "Crying in H Mart",
        "Michelle Zauner", 2021, 4.32, 680000,
        "Biography & Memoir", "Biography & Memoir",
        "memoir family grief food music identity korean-american moving",
        "9780525657743",
    ),
    (
        "It Ends with Us",
        "Colleen Hoover", 2016, 4.15, 3600000,
        "Romance", "Romance",
        "contemporary-romance drama emotional love relationships bestselling",
        "9781501110368",
    ),
    (
        "The Love Hypothesis",
        "Ali Hazelwood", 2021, 4.14, 1550000,
        "Romance", "Romance|Humor & Comics",
        "romantic-comedy academia science contemporary-romance witty love",
        "9780593336823",
    ),
    (
        "Beach Read",
        "Emily Henry", 2020, 4.02, 1320000,
        "Romance", "Romance|Humor & Comics",
        "contemporary-romance writers witty summer love humor drama",
        "9781984806734",
    ),
    (
        "Book Lovers",
        "Emily Henry", 2022, 4.14, 1280000,
        "Romance", "Romance|Humor & Comics",
        "romantic-comedy books publishing witty contemporary-romance enemies-to-lovers",
        "9780593334836",
    ),
    (
        "Iron Flame",
        "Rebecca Yarros", 2023, 4.37, 1380000,
        "Fantasy", "Fantasy|Romance",
        "fantasy dragons magic academy romance epic-fantasy action",
        "9781649374172",
    ),
    (
        "A Court of Thorns and Roses",
        "Sarah J. Maas", 2015, 4.18, 2900000,
        "Fantasy", "Fantasy|Romance|Young Adult",
        "fantasy fae magic romance adventure young-adult epic-fantasy",
        "9781619634442",
    ),
    (
        "A Court of Mist and Fury",
        "Sarah J. Maas", 2016, 4.64, 2150000,
        "Fantasy", "Fantasy|Romance|Young Adult",
        "fantasy magic romance fae adventure epic-fantasy action",
        "9781619634466",
    ),
    (
        "The Song of Achilles",
        "Madeline Miller", 2011, 4.33, 1820000,
        "Historical Fiction", "Historical Fiction|Fantasy|Romance",
        "greek-mythology historical-fiction romance epic tragedy literary-fiction",
        "9780062060624",
    ),
    (
        "Babel: Or the Necessity of Violence",
        "R.F. Kuang", 2022, 4.24, 490000,
        "Fantasy", "Fantasy|Historical Fiction",
        "dark-academia historical-fantasy oxford language magic empire literary",
        "9780063021426",
    ),
    (
        "Yellowface",
        "R.F. Kuang", 2023, 3.84, 650000,
        "Mystery & Thriller", "Mystery & Thriller|Humor & Comics",
        "satire publishing contemporary-fiction suspense drama dark-humor",
        "9780063250833",
    ),
    (
        "The Three-Body Problem",
        "Cixin Liu", 2014, 4.09, 430000,
        "Science Fiction", "Science Fiction|Science & Tech",
        "hard-sci-fi physics aliens first-contact space china speculative",
        "9780765382030",
    ),
    (
        "Dark Matter",
        "Blake Crouch", 2016, 4.14, 690000,
        "Science Fiction", "Science Fiction|Mystery & Thriller",
        "sci-fi thriller multiverse quantum-physics fast-paced suspense mind-bending",
        "9781101904220",
    ),
    (
        "Recursion",
        "Blake Crouch", 2019, 4.16, 360000,
        "Science Fiction", "Science Fiction|Mystery & Thriller",
        "sci-fi time-travel memory thriller neuroscience suspense mind-bending",
        "9781524759780",
    ),
    (
        "Klara and the Sun",
        "Kazuo Ishiguro", 2021, 3.79, 420000,
        "Science Fiction", "Science Fiction|Classics",
        "artificial-intelligence literary-fiction sci-fi robots humanity future",
        "9780593318171",
    ),
    (
        "The Guest List",
        "Lucy Foley", 2020, 3.84, 1120000,
        "Mystery & Thriller", "Mystery & Thriller",
        "mystery thriller whodunit wedding island suspense secrets",
        "9780062868930",
    ),
    (
        "None of This Is True",
        "Lisa Jewell", 2023, 4.16, 610000,
        "Mystery & Thriller", "Mystery & Thriller",
        "psychological-thriller suspense podcast dark-secrets twist mystery",
        "9781982179007",
    ),
    (
        "The Maid",
        "Nita Prose", 2022, 3.80, 590000,
        "Mystery & Thriller", "Mystery & Thriller",
        "cozy-mystery hotel detective crime whodunit heartwarming suspense",
        "9780593356159",
    ),
    (
        "Anxious People",
        "Fredrik Backman", 2019, 4.21, 1080000,
        "Humor & Comics", "Humor & Comics|Mystery & Thriller",
        "contemporary-fiction humor heartwarming swedish-fiction empathy drama",
        "9781501160837",
    ),
    (
        "A Gentleman in Moscow",
        "Amor Towles", 2016, 4.34, 790000,
        "Historical Fiction", "Historical Fiction|Classics",
        "historical-fiction russia hotel literary-fiction witty elegant drama",
        "9780670026197",
    ),
    (
        "Pachinko",
        "Min Jin Lee", 2017, 4.31, 610000,
        "Historical Fiction", "Historical Fiction|Classics",
        "historical-fiction family-saga korea japan immigration literary-fiction",
        "9781455563937",
    ),
    (
        "Normal People",
        "Sally Rooney", 2018, 3.82, 1480000,
        "Romance", "Romance|Classics",
        "literary-fiction contemporary ireland coming-of-age relationships drama",
        "9781984822178",
    ),
    (
        "The Women",
        "Kristin Hannah", 2024, 4.60, 740000,
        "Historical Fiction", "Historical Fiction",
        "historical-fiction vietnam-war nurses courage drama emotional bestselling",
        "9781250178633",
    ),
    (
        "Demon Copperhead",
        "Barbara Kingsolver", 2022, 4.49, 640000,
        "Classics", "Classics|Historical Fiction",
        "literary-fiction coming-of-age appalachia social-commentary resilience",
        "9780063251922",
    ),
]


def _normalize_title_key(title: str) -> str:
    """Normalize title before ':' or '(' to prevent duplicate editions."""
    t = str(title).lower().strip()
    for sep in (":", "("):
        if sep in t:
            t = t.split(sep, 1)[0].strip()
    return " ".join(t.split())


def enrich_catalog() -> int:
    import json
    from src.config import REPORTS_DIR

    books_path = PROCESSED_DATA_DIR / "books_clean.csv"
    books_df = pd.read_csv(books_path)

    # Keep only curated base books (book_id <= 10000) so script is idempotent on reruns
    base_df = books_df[books_df["book_id"] <= 10000].copy()
    existing_keys = {_normalize_title_key(t) for t in base_df["title"]}

    new_rows = []
    next_book_id = 10001
    next_gid = 90000001

    for title, authors, year, avg_r, r_cnt, p_genre, genres, top_tags, isbn13 in MODERN_BOOKS:
        t_key = _normalize_title_key(title)
        if t_key in existing_keys:
            continue
        existing_keys.add(t_key)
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

    # Refresh SQLite database safely (upserts + prunes unreferenced stale rows, preserves real shelves)
    db = BookDatabase()
    total_seeded = db.seed_books(enriched_df, prune_unreferenced=True)
    db.reset_demo_users_with_curated_profiles(enriched_df)

    # Update dataset_stats.json with honest enriched catalog counts & actual year span
    added_years = [int(r["original_publication_year"]) for r in new_rows]
    stats_path = REPORTS_DIR / "dataset_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        stats["modern_bestsellers_added"] = int(len(new_rows))
        stats["modern_year_min"] = int(min(added_years)) if added_years else 0
        stats["modern_year_max"] = int(max(added_years)) if added_years else 0
        stats["enriched_catalog_books_count"] = int(len(enriched_df))
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

    # Refit Content-Based TF-IDF over the full curated + modern catalog
    cb_model = ContentBasedRecommender().fit(enriched_df)
    cb_model.save(MODELS_DIR / "content_based.joblib")

    year_span = f"{min(added_years)}-{max(added_years)}" if added_years else "N/A"
    print(f"Added {len(new_rows)} curated contemporary bestsellers ({year_span}). Total curated catalog: {total_seeded:,} books.")
    print("Refreshed SQLite demo personas and Content-Based TF-IDF model!")
    return len(new_rows)


if __name__ == "__main__":
    enrich_catalog()
