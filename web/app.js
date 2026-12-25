/* ==========================================================================
   Folio — Modern Client for AI Book Recommendation System
   ========================================================================== */

const state = {
  genres: [],
  demoUsers: [],
  user: null,
  activeView: "for-you",
  algorithm: "hybrid",
  forYouGenre: "All Genres",
  browseQuery: "",
  browseGenre: "All Genres",
  similarMatches: [],
  selectedSeedBookId: 1,
  evalLoaded: false,
  profileSelectedGenres: new Set(),
  registerSelectedGenres: new Set(["Psychology & Self-Help", "Business & Economics", "Science Fiction"]),
  bookCache: new Map(),
  drawerBookId: null,
};

// ---------------------------------------------------------------------------
// API & Theme Helpers
// ---------------------------------------------------------------------------
async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatVotes(n) {
  const num = Number(n || 0);
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M ratings`;
  if (num >= 1_000) return `${Math.round(num / 1_000)}k ratings`;
  return `${num} ratings`;
}

function applyTheme(themeName) {
  const allowed = ["light", "dark", "contrast"];
  const theme = allowed.includes(themeName) ? themeName : "light";
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("folio_theme", theme);
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    const active = btn.dataset.themeChoice === theme;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

let toastTimer = null;
function showToast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 2800);
}

function starSvg(size = 14) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
}

function bookmarkSvg(filled) {
  return `<svg width="13" height="13" viewBox="0 0 24 24" fill="${filled ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path></svg>`;
}

// ---------------------------------------------------------------------------
// High-Res Cover Art & Reusable Book Components
// ---------------------------------------------------------------------------
const GENRE_CLOTH_COLORS = {
  "Fantasy": "#312E81",
  "Science Fiction": "#1E3A8A",
  "Mystery & Thriller": "#3F1D38",
  "Romance": "#881337",
  "Historical Fiction": "#45322E",
  "Classics": "#1E293B",
  "Philosophy & Religion": "#312E81",
  "Psychology & Self-Help": "#0F4C5C",
  "Science & Tech": "#0C4A6E",
  "History": "#5B3A29",
  "Biography & Memoir": "#334155",
  "Horror": "#27272A",
  "Business & Economics": "#134E4A",
  "Poetry & Arts": "#581C87",
  "Young Adult": "#1D4ED8",
  "Humor & Comics": "#365314",
};

function buildClothCoverHtml(title, author, genre) {
  const bg = GENRE_CLOTH_COLORS[genre] || "#1E3A8A";
  return `
    <div class="cloth-cover" style="--cloth-bg:${bg}">
      <span class="cloth-genre">${escapeHtml(genre || "Book")}</span>
      <span class="cloth-title">${escapeHtml(title || "Untitled")}</span>
      <span class="cloth-author">${escapeHtml(author || "")}</span>
    </div>
  `;
}

window.handleCoverError = function handleCoverError(imgEl) {
  // Tier 1 fallback: if Goodreads HD (l/) failed, try standard (m/) once before cloth cover
  const src = imgEl.getAttribute("src") || "";
  if (!imgEl.dataset.triedMedium && /\/\d+l\//.test(src)) {
    imgEl.dataset.triedMedium = "1";
    imgEl.src = src.replace(/(\d+)l\//, "$1m/");
    return;
  }
  const frame = imgEl.parentElement;
  if (!frame) return;
  frame.innerHTML = buildClothCoverHtml(
    imgEl.dataset.title,
    imgEl.dataset.author,
    imgEl.dataset.genre
  );
};

function renderCoverArt(book) {
  const url = String(book.image_url || "");
  const title = book.title || "Untitled";
  const author = book.authors || "";
  const genre = book.primary_genre || "Book";
  const hasRealPhoto = url && !url.includes("nophoto");

  if (!hasRealPhoto) {
    return buildClothCoverHtml(title, author, genre);
  }
  return `<img src="${escapeHtml(url)}" alt="Cover of ${escapeHtml(title)}" data-title="${escapeHtml(title)}" data-author="${escapeHtml(author)}" data-genre="${escapeHtml(genre)}" loading="lazy" onerror="window.handleCoverError(this)" />`;
}

function cacheBooks(books) {
  (books || []).forEach((b) => {
    if (b && b.book_id != null) {
      const prev = state.bookCache.get(b.book_id) || {};
      state.bookCache.set(b.book_id, { ...prev, ...b });
    }
  });
}

function renderStarRater(bookId, currentRating, size = 14) {
  const rated = Math.round(Number(currentRating || 0));
  let buttons = "";
  for (let s = 1; s <= 5; s++) {
    const filled = s <= rated ? " is-filled" : "";
    buttons += `<button type="button" class="star-btn${filled}" data-rate-book="${bookId}" data-stars="${s}" aria-label="Rate ${s} out of 5 stars" title="Rate ${s} stars">${starSvg(size)}</button>`;
  }
  return `<div class="star-rater" data-book-stars="${bookId}">${buttons}</div>`;
}

function cleanReasonText(raw) {
  return String(raw || "").replaceAll(" • ", ". ");
}

function renderBookItem(book, opts = {}) {
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);
  const badgeText = opts.badge || "";

  return `
    <article class="book-item">
      <button type="button" class="book-cover-trigger" data-open-book="${bid}" aria-label="View details for ${title}">
        <div class="book-cover-frame">
          ${renderCoverArt(book)}
        </div>
        ${badgeText ? `<span class="book-match-tag">${escapeHtml(badgeText)}</span>` : ""}
      </button>
      <button type="button" class="book-title-btn" data-open-book="${bid}">
        <h3 class="book-title" title="${title}">${title}</h3>
      </button>
      <p class="book-author" title="${author}">${author}</p>
      <div class="book-meta-row">
        <span class="rating-pill">${starSvg(12)} ${avg}</span>
        <span class="genre-tag">${genre}</span>
      </div>
      <div class="book-actions">
        ${renderStarRater(bid, userRating, 14)}
        <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}" aria-label="${isSaved ? "Remove from shelf" : "Save to shelf"}">
          ${bookmarkSvg(isSaved)}
          <span>${isSaved ? "Saved" : "Save"}</span>
        </button>
      </div>
    </article>
  `;
}

function renderSpotlightBook(book, algoKey, nRatings) {
  const container = document.getElementById("featured-pick");
  if (!book) {
    container.innerHTML = `<div class="empty-state">No books match this genre filter yet. Select All genres to view your top picks.</div>`;
    return;
  }
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const year = book.original_publication_year || "";
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const votes = formatVotes(book.ratings_count);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);
  const ambientUrl = book.image_url && !String(book.image_url).includes("nophoto")
    ? `background-image:url('${escapeHtml(book.image_url)}')`
    : "";

  const scoreLabel =
    (algoKey === "tf_ncf" || algoKey === "svd") && nRatings > 0
      ? `Predicted ${Number(book.predicted_rating).toFixed(1)} / 5`
      : `${Math.round(book.match_score)}% match`;

  container.innerHTML = `
    ${ambientUrl ? `<div class="spotlight-ambient" style="${ambientUrl}" aria-hidden="true"></div>` : ""}
    <div class="spotlight-layout">
      <button type="button" class="spotlight-cover-btn" data-open-book="${bid}" aria-label="Inspect ${title}">
        <div class="book-cover-frame">
          ${renderCoverArt(book)}
        </div>
      </button>
      <div>
        <div class="spotlight-kicker">
          <span class="match-pill">${escapeHtml(scoreLabel)}</span>
          <span class="spotlight-tag">Top pick for you</span>
        </div>
        <button type="button" class="spotlight-title-btn" data-open-book="${bid}">
          <h2 class="spotlight-title">${title}</h2>
        </button>
        <p class="spotlight-author">${author}${year ? `, ${year}` : ""}</p>
        <div class="spotlight-meta">
          <span class="rating-pill">${starSvg(13)} ${avg}</span>
          <span class="genre-tag">${escapeHtml(votes)}</span>
          <span class="genre-tag">${genre}</span>
        </div>
        <p class="spotlight-reason">${escapeHtml(cleanReasonText(book.reason))}</p>
        <div class="spotlight-actions">
          ${renderStarRater(bid, userRating, 16)}
          <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}">
            ${bookmarkSvg(isSaved)}
            <span>${isSaved ? "Saved" : "Save"}</span>
          </button>
          <button type="button" class="btn btn-secondary" data-open-book="${bid}" style="padding:5px 12px;font-size:0.78rem">Details</button>
        </div>
      </div>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Slide-Over Book Detail Drawer
// ---------------------------------------------------------------------------
async function openBookDrawer(bookId) {
  let book = state.bookCache.get(bookId);
  if (!book || !book.top_tags) {
    try {
      const res = await api(`/api/books/${bookId}`);
      book = { ...(book || {}), ...res.book };
      state.bookCache.set(bookId, book);
    } catch {
      if (!book) return;
    }
  }
  state.drawerBookId = bookId;
  renderDrawerContent(book);
  document.getElementById("book-drawer").hidden = false;
}

function renderDrawerContent(book) {
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const year = book.original_publication_year || "";
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const votes = formatVotes(book.ratings_count);
  const genres = String(book.genres || book.primary_genre || "").split("|").filter(Boolean);
  const tags = String(book.top_tags || "").split(/\s+/).filter(Boolean).slice(0, 10);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);
  const ambientUrl = book.image_url && !String(book.image_url).includes("nophoto")
    ? `background-image:url('${escapeHtml(book.image_url)}')`
    : "";

  const drawerContent = document.getElementById("drawer-content");
  drawerContent.innerHTML = `
    <div class="drawer-hero">
      ${ambientUrl ? `<div class="spotlight-ambient" style="${ambientUrl}" aria-hidden="true"></div>` : ""}
      <div class="drawer-cover-wrap">
        <div class="book-cover-frame">${renderCoverArt(book)}</div>
      </div>
      <h2 class="drawer-title" id="drawer-book-title">${title}</h2>
      <p class="drawer-author">${author}${year ? `, ${year}` : ""}</p>
      <div class="drawer-stats-row">
        <span class="rating-pill">${starSvg(14)} ${avg}</span>
        <span class="genre-tag">${escapeHtml(votes)}</span>
        ${book.match_score ? `<span class="match-pill">${Math.round(book.match_score)}% match</span>` : ""}
      </div>
    </div>

    <div class="drawer-body">
      ${book.reason ? `<div class="drawer-reason-box"><strong>Why Folio picked this:</strong> ${escapeHtml(cleanReasonText(book.reason))}</div>` : ""}

      <div class="drawer-rate-row">
        <span style="font-size:0.86rem;font-weight:600">${userRating ? `Your rating: ${userRating}/5` : "Rate this book"}</span>
        ${renderStarRater(bid, userRating, 18)}
      </div>

      <div class="drawer-actions">
        <button type="button" class="btn ${isSaved ? "btn-secondary" : "btn-primary"}" data-toggle-shelf="${bid}">
          ${bookmarkSvg(isSaved)}
          <span>${isSaved ? "Saved to shelf" : "Save to reading list"}</span>
        </button>
        <button type="button" class="btn btn-secondary" data-find-similar="${bid}">Find similar books</button>
      </div>

      ${genres.length ? `
        <div class="drawer-section">
          <h3>Genres</h3>
          <div class="pill-list">${genres.map((g) => `<span class="pill-static">${escapeHtml(g)}</span>`).join("")}</div>
        </div>
      ` : ""}

      ${tags.length ? `
        <div class="drawer-section">
          <h3>Key topics and themes</h3>
          <div class="pill-list">${tags.map((t) => `<span class="pill-static">${escapeHtml(t.replaceAll("-", " "))}</span>`).join("")}</div>
        </div>
      ` : ""}
    </div>
  `;
}

function closeBookDrawer() {
  document.getElementById("book-drawer").hidden = true;
  state.drawerBookId = null;
}

// ---------------------------------------------------------------------------
// Reader Header & Horizontal Genre Chips
// ---------------------------------------------------------------------------
function updateHeaderReader() {
  const u = state.user;
  if (!u) return;
  const firstName = u.display_name.split("(")[0].trim();
  document.getElementById("reader-avatar").textContent = firstName.charAt(0).toUpperCase();
  document.getElementById("reader-name").textContent = firstName;
  document.getElementById("reader-badge").textContent =
    u.ratings_count === 0 ? "Cold start (0 ratings)" : `${u.ratings_count} ratings`;

  const demoList = document.getElementById("demo-user-list");
  demoList.innerHTML = state.demoUsers
    .map((du) => {
      const isCurrent = du.user_id === u.user_id;
      const parts = du.display_name.split("(");
      const cleanName = parts[0].trim();
      const subtitle = parts[1] ? parts[1].replace(")", "").trim() : du.username;
      const countText = isCurrent
        ? (u.ratings_count === 0 ? "Cold start" : `${u.ratings_count} ratings`)
        : du.stage;
      return `
        <button type="button" class="demo-option${isCurrent ? " is-current" : ""}" data-switch-user="${du.user_id}">
          <span>
            <span class="demo-option-name">${escapeHtml(cleanName)}</span>
            <span class="demo-option-sub">${escapeHtml(subtitle)}</span>
          </span>
          <span class="demo-stage-tag">${escapeHtml(countText)}</span>
        </button>
      `;
    })
    .join("");
}

function updateStageTrack(stage) {
  const order = ["cold_start", "warm_up", "full_hybrid"];
  const activeIdx = order.indexOf(stage);
  document.querySelectorAll("#stage-track .stage-item").forEach((el) => {
    const idx = order.indexOf(el.dataset.stage);
    el.classList.remove("is-done", "is-current");
    if (idx < activeIdx) el.classList.add("is-done");
    if (idx === activeIdx) el.classList.add("is-current");
  });
}

function renderForYouGenreChips() {
  const chipGenres = [
    "All Genres",
    "Psychology & Self-Help",
    "Business & Economics",
    "Science & Tech",
    "Fantasy",
    "Science Fiction",
    "Mystery & Thriller",
    "Biography & Memoir",
    "History",
    "Historical Fiction",
    "Romance",
    "Classics",
    "Philosophy & Religion",
  ].filter((g) => g === "All Genres" || state.genres.includes(g));

  const bar = document.getElementById("foryou-genre-chips");
  bar.innerHTML = chipGenres
    .map((g) => {
      const active = state.forYouGenre === g;
      const label = g === "All Genres" ? "All genres" : g;
      return `<button type="button" class="genre-chip${active ? " is-active" : ""}" data-foryou-genre="${escapeHtml(g)}" aria-pressed="${active}">${escapeHtml(label)}</button>`;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// View Loaders
// ---------------------------------------------------------------------------
async function loadForYou() {
  if (!state.user) return;
  const params = new URLSearchParams({
    user_id: state.user.user_id,
    algorithm: state.algorithm,
    genre: state.forYouGenre,
    limit: "16",
  });
  const data = await api(`/api/recommendations?${params}`);
  state.user = data.user;
  cacheBooks(data.books);
  updateHeaderReader();

  const firstName = state.user.display_name.split("(")[0].trim();
  document.getElementById("foryou-heading").textContent = `Picked for ${firstName}`;
  document.getElementById("foryou-strategy").textContent = data.strategy_note;
  updateStageTrack(state.user.ai_mode.stage);
  document.getElementById("cold-start-callout").hidden = state.user.ratings_count > 0;

  const [topPick, ...rest] = data.books;
  renderSpotlightBook(topPick, state.algorithm, state.user.ratings_count);

  const countEl = document.getElementById("foryou-count");
  countEl.textContent = rest.length ? `${rest.length} titles` : "";

  const grid = document.getElementById("foryou-grid");
  if (!rest.length) {
    grid.innerHTML = `<div class="empty-state">No additional titles for this filter.</div>`;
    return;
  }
  grid.innerHTML = rest
    .map((b) => {
      const badge =
        (state.algorithm === "tf_ncf" || state.algorithm === "svd") && state.user.ratings_count > 0
          ? `${Number(b.predicted_rating).toFixed(1)} pred`
          : `${Math.round(b.match_score)}%`;
      return renderBookItem(b, { badge });
    })
    .join("");
}

async function loadBrowse() {
  const params = new URLSearchParams({
    q: state.browseQuery,
    genre: state.browseGenre,
    limit: "25",
  });
  const data = await api(`/api/books/search?${params}`);
  cacheBooks(data.books);

  const statusEl = document.getElementById("browse-status");
  if (state.browseQuery.trim()) {
    statusEl.textContent = `Results for "${state.browseQuery.trim()}" (${data.books.length})`;
  } else if (state.browseGenre !== "All Genres") {
    statusEl.textContent = `Most-read books in ${state.browseGenre}`;
  } else {
    statusEl.textContent = "Most-read books across the catalog";
  }

  const grid = document.getElementById("browse-grid");
  if (!data.books.length) {
    grid.innerHTML = `<div class="empty-state">No books matched your search. Try an author name or broader term.</div>`;
    return;
  }
  grid.innerHTML = data.books
    .map((b) => {
      const r = state.user?.ratings_map?.[String(b.book_id)];
      return renderBookItem(b, { badge: r ? `Rated ${r}/5` : "" });
    })
    .join("");
}

async function searchSimilarSeeds(query) {
  const data = await api(`/api/books/search?q=${encodeURIComponent(query)}&limit=20`);
  cacheBooks(data.books);
  state.similarMatches = data.books;
  const select = document.getElementById("similar-book-select");
  if (!data.books.length) {
    select.innerHTML = `<option value="">No matching books found</option>`;
    return;
  }
  select.innerHTML = data.books
    .map((b) => `<option value="${b.book_id}">${escapeHtml(b.title)} — ${escapeHtml(b.authors)}</option>`)
    .join("");
  state.selectedSeedBookId = data.books[0].book_id;
  await loadSimilarForBook(state.selectedSeedBookId);
}

async function loadSimilarForBook(bookId) {
  if (!bookId) return;
  const data = await api(`/api/books/${bookId}/similar?limit=10`);
  cacheBooks([data.seed, ...data.books]);
  const s = data.seed;
  const panel = document.getElementById("seed-book-panel");
  const genresClean = String(s.genres || "").split("|").filter(Boolean).join(", ");
  panel.innerHTML = `
    <div class="seed-layout">
      <button type="button" class="spotlight-cover-btn" data-open-book="${s.book_id}" aria-label="View ${escapeHtml(s.title)}">
        <div class="book-cover-frame">${renderCoverArt(s)}</div>
      </button>
      <div>
        <div class="spotlight-kicker">
          <span class="match-pill">Reference book</span>
        </div>
        <h2 class="spotlight-title">${escapeHtml(s.title)}</h2>
        <p class="spotlight-author">${escapeHtml(s.authors)}${s.original_publication_year ? `, ${s.original_publication_year}` : ""}</p>
        <div class="spotlight-meta">
          <span class="rating-pill">${starSvg(13)} ${Number(s.average_rating).toFixed(2)}</span>
          <span class="genre-tag">${escapeHtml(genresClean || s.primary_genre)}</span>
        </div>
        ${s.top_tags ? `<p class="seed-tags"><strong>Themes:</strong> ${escapeHtml(s.top_tags)}</p>` : ""}
      </div>
    </div>
  `;

  const grid = document.getElementById("similar-grid");
  grid.innerHTML = data.books
    .map((b) => renderBookItem(b, { badge: `${Math.round(b.similarity_pct)}%` }))
    .join("");
}

async function loadExplore() {
  if (!state.user) return;
  const data = await api(`/api/explore?user_id=${state.user.user_id}&limit=10`);
  cacheBooks(data.books);
  const bar = document.getElementById("genre-bridge-bar");
  const knownHtml = data.known_genres.length
    ? data.known_genres.map((g) => `<span class="pill-static">${escapeHtml(g)}</span>`).join("")
    : `<span class="muted-note">No genres set yet</span>`;
  const freshHtml = data.discovered_genres.length
    ? data.discovered_genres.map((g) => `<span class="pill-static">${escapeHtml(g)}</span>`).join("")
    : `<span class="muted-note">All genres already explored</span>`;

  bar.innerHTML = `
    <div class="bridge-box">
      <p class="bridge-label">Genres already in your profile</p>
      <div class="pill-list">${knownHtml}</div>
    </div>
    <div class="bridge-box fresh">
      <p class="bridge-label">New genres curated for you</p>
      <div class="pill-list">${freshHtml}</div>
    </div>
  `;

  const grid = document.getElementById("explore-grid");
  if (!data.books.length) {
    grid.innerHTML = `<div class="empty-state">You have explored every primary genre in the catalog.</div>`;
    return;
  }
  grid.innerHTML = data.books
    .map((b) => renderBookItem(b, { badge: `${Math.round(b.bridge_score)}% bridge` }))
    .join("");
}

async function loadShelf() {
  if (!state.user) return;
  const data = await api(`/api/user/${state.user.user_id}`);
  state.user = data.user;
  updateHeaderReader();

  document.getElementById("shelf-heading").textContent = `${state.user.display_name.split("(")[0].trim()}'s reading shelf`;

  state.profileSelectedGenres = new Set(state.user.favorite_genres || []);
  const pillWrap = document.getElementById("profile-genre-pills");
  pillWrap.innerHTML = state.genres
    .map(
      (g) =>
        `<button type="button" class="genre-toggle${state.profileSelectedGenres.has(g) ? " is-selected" : ""}" data-profile-genre="${escapeHtml(g)}">${escapeHtml(g)}</button>`
    )
    .join("");

  const rlWrap = document.getElementById("reading-list-container");
  if (!data.reading_list.length) {
    rlWrap.innerHTML = `<p class="muted-note">No saved books yet. Click Save on any book to build your reading list.</p>`;
  } else {
    rlWrap.innerHTML = `<div class="history-list">${data.reading_list
      .map(
        (b) => `
        <div class="history-row">
          <div>
            <span class="history-title">${escapeHtml(b.title)}</span>
            <span class="history-sub">${escapeHtml(b.authors)} (${escapeHtml(b.primary_genre)})</span>
          </div>
          <button type="button" class="remove-btn" data-toggle-shelf="${b.book_id}">Remove</button>
        </div>`
      )
      .join("")}</div>`;
  }

  const barWrap = document.getElementById("genre-breakdown-bars");
  if (!data.genre_breakdown.length) {
    barWrap.innerHTML = `<p class="muted-note">Rate books to see your personal genre breakdown here.</p>`;
  } else {
    const maxCnt = Math.max(...data.genre_breakdown.map((x) => x.count));
    barWrap.innerHTML = data.genre_breakdown
      .slice(0, 8)
      .map((item) => {
        const pct = Math.max(8, Math.round((item.count / maxCnt) * 100));
        return `
          <div class="bar-row">
            <span>${escapeHtml(item.genre)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
            <span style="text-align:right;font-weight:700">${item.count}</span>
          </div>
        `;
      })
      .join("");
  }

  document.getElementById("rated-books-count").textContent = `${data.ratings_history.length} total`;
  const histWrap = document.getElementById("ratings-history-list");
  if (!data.ratings_history.length) {
    histWrap.innerHTML = `<p class="muted-note">No books rated yet. Rate a book from For you or Catalog to unlock Full AI Hybrid recommendations.</p>`;
  } else {
    histWrap.innerHTML = data.ratings_history
      .map(
        (r) => `
        <div class="history-row">
          <div>
            <span class="history-title">${escapeHtml(r.title)}</span>
            <span class="history-sub">${escapeHtml(r.authors)} (${escapeHtml(r.primary_genre)})</span>
          </div>
          <div class="history-controls">
            ${renderStarRater(r.book_id, r.rating, 14)}
            <button type="button" class="remove-btn" data-delete-rating="${r.book_id}">Remove</button>
          </div>
        </div>`
      )
      .join("");
  }
}

async function loadEvaluation() {
  if (state.evalLoaded) return;
  const data = await api("/api/evaluation");
  const stats = data.dataset_stats || {};
  const ev = data.evaluation || {};

  const totalCatalog = stats.enriched_catalog_books_count || stats.catalog_books_count || 1500;
  const kpiEl = document.getElementById("eval-kpi-strip");
  kpiEl.innerHTML = `
    <div class="kpi-cell"><span class="kpi-value">${Number(totalCatalog).toLocaleString()}</span><span class="kpi-label">Curated iconic & modern books</span></div>
    <div class="kpi-cell"><span class="kpi-value">${Number(stats.train_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Training ratings (80%)</span></div>
    <div class="kpi-cell"><span class="kpi-value">${Number(stats.test_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Held-out test ratings (20%)</span></div>
    <div class="kpi-cell"><span class="kpi-value">${stats.matrix_sparsity_pct || 0}%</span><span class="kpi-label">Interaction matrix sparsity</span></div>
  `;

  const proto = ev.evaluation_protocol || {};
  document.getElementById("eval-protocol-note").textContent =
    `Top-${proto.top_k || 10} across ${proto.ranking_users_sampled || 400} sampled test readers`;

  const modelsObj = ev.models || {};
  const entries = Object.entries(modelsObj);
  if (entries.length) {
    const minRmse = Math.min(...entries.map(([, m]) => m.rmse));
    const minMae = Math.min(...entries.map(([, m]) => m.mae));
    const maxP10 = Math.max(...entries.map(([, m]) => m.precision_at_10));
    const maxR10 = Math.max(...entries.map(([, m]) => m.recall_at_10));
    const maxN10 = Math.max(...entries.map(([, m]) => m.ndcg_at_10));
    const maxCov = Math.max(...entries.map(([, m]) => m.catalog_coverage_pct));

    const tbody = document.querySelector("#eval-metrics-table tbody");
    tbody.innerHTML = entries
      .map(([name, m]) => {
        const isHybrid = name.toLowerCase().includes("hybrid");
        return `
          <tr class="${isHybrid ? "is-hybrid" : ""}">
            <td>${escapeHtml(name)}</td>
            <td class="num${m.rmse === minRmse ? " is-best" : ""}">${m.rmse.toFixed(4)}</td>
            <td class="num${m.mae === minMae ? " is-best" : ""}">${m.mae.toFixed(4)}</td>
            <td class="num${m.precision_at_10 === maxP10 ? " is-best" : ""}">${m.precision_at_10.toFixed(4)}</td>
            <td class="num${m.recall_at_10 === maxR10 ? " is-best" : ""}">${m.recall_at_10.toFixed(4)}</td>
            <td class="num${m.ndcg_at_10 === maxN10 ? " is-best" : ""}">${m.ndcg_at_10.toFixed(4)}</td>
            <td class="num${m.catalog_coverage_pct === maxCov ? " is-best" : ""}">${m.catalog_coverage_pct.toFixed(1)}%</td>
            <td class="num">${m.avg_unique_genres_top10.toFixed(2)}</td>
          </tr>
        `;
      })
      .join("");
  }

  const bench = data.research_benchmarks || {};
  const researchGrid = document.getElementById("eval-research-grid");
  const topkRows = bench.topk_sensitivity?.hybrid || [];
  const latencyRows = bench.api_latency || [];
  if (topkRows.length || latencyRows.length) {
    researchGrid.hidden = false;
    document.querySelector("#eval-topk-table tbody").innerHTML = topkRows
      .map(
        (r) => `
        <tr class="${r.k === 10 ? "is-hybrid" : ""}">
          <td>Top-${r.k}</td>
          <td class="num">${Number(r.precision).toFixed(4)}</td>
          <td class="num">${Number(r.recall).toFixed(4)}</td>
          <td class="num">${Number(r.ndcg).toFixed(4)}</td>
          <td class="num">${Number(r.coverage_pct).toFixed(1)}%</td>
          <td class="num">${Number(r.avg_genres).toFixed(2)}</td>
        </tr>`
      )
      .join("");
    document.querySelector("#eval-latency-table tbody").innerHTML = latencyRows
      .map(
        (r) => `
        <tr>
          <td>${escapeHtml(r.label)}</td>
          <td class="num is-best">${Number(r.mean_ms).toFixed(1)}</td>
          <td class="num">${Number(r.p95_ms).toFixed(1)}</td>
          <td class="num">${Number(r.min_ms).toFixed(1)} / ${Number(r.max_ms).toFixed(1)}</td>
        </tr>`
      )
      .join("");
  }

  const figWrap = document.getElementById("eval-figures-grid");
  figWrap.innerHTML = (data.figures || [])
    .map(
      (f, idx) => `
      <figure class="figure-card${idx === 2 ? " wide" : ""}">
        <button type="button" class="figure-img-btn" aria-label="Zoom ${escapeHtml(f.title)}" data-zoom-src="${escapeHtml(f.url)}" data-zoom-caption="${escapeHtml(f.title)}: ${escapeHtml(f.caption)}">
          <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" loading="lazy" />
        </button>
        <figcaption class="figure-meta">
          <h3>${escapeHtml(f.title)}</h3>
          <p>${escapeHtml(f.caption)}</p>
        </figcaption>
      </figure>`
    )
    .join("");

  state.evalLoaded = true;
}

// ---------------------------------------------------------------------------
// View Navigation & Actions
// ---------------------------------------------------------------------------
async function switchView(viewName) {
  state.activeView = viewName;
  document.querySelectorAll(".nav-link").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  document.querySelectorAll(".view").forEach((sec) => {
    const active = sec.id === `view-${viewName}`;
    sec.hidden = !active;
    sec.classList.toggle("is-active", active);
  });
  window.scrollTo({ top: 0, behavior: "instant" });

  if (viewName === "for-you") await loadForYou();
  else if (viewName === "browse") await loadBrowse();
  else if (viewName === "similar") {
    if (!state.similarMatches.length) {
      await searchSimilarSeeds(document.getElementById("similar-search-input").value || "Atomic Habits");
    }
  } else if (viewName === "explore") await loadExplore();
  else if (viewName === "shelf") await loadShelf();
  else if (viewName === "results") await loadEvaluation();
}

async function selectUser(userId) {
  const data = await api(`/api/user/${userId}`);
  state.user = data.user;
  localStorage.setItem("folio_user_id", String(userId));
  updateHeaderReader();
  closePopover();
  await switchView(state.activeView);
}

function closePopover() {
  const pop = document.getElementById("reader-popover");
  pop.hidden = true;
  document.getElementById("reader-trigger").setAttribute("aria-expanded", "false");
}

function renderRegisterGenrePills() {
  const wrap = document.getElementById("register-genre-pills");
  wrap.innerHTML = state.genres
    .map(
      (g) =>
        `<button type="button" class="genre-toggle${state.registerSelectedGenres.has(g) ? " is-selected" : ""}" data-reg-genre="${escapeHtml(g)}">${escapeHtml(g)}</button>`
    )
    .join("");
}

function bindEvents() {
  // Theme switcher
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
  });

  // Quick search button & "/" keyboard shortcut
  document.getElementById("quick-search-btn").addEventListener("click", async () => {
    await switchView("browse");
    document.getElementById("browse-search-input").focus();
  });

  // Navigation tabs
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.getElementById("brand-home").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("for-you");
  });

  // Algorithm switcher
  document.querySelectorAll("#algo-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.algorithm = btn.dataset.algo;
      document.querySelectorAll("#algo-selector .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      await loadForYou();
    });
  });

  // Browse search & genre filter
  let searchTimer = null;
  document.getElementById("browse-search-input").addEventListener("input", (e) => {
    state.browseQuery = e.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadBrowse(), 220);
  });
  document.getElementById("browse-genre-filter").addEventListener("change", async (e) => {
    state.browseGenre = e.target.value;
    await loadBrowse();
  });

  // Similar search & dropdown
  let simTimer = null;
  document.getElementById("similar-search-input").addEventListener("input", (e) => {
    clearTimeout(simTimer);
    simTimer = setTimeout(() => searchSimilarSeeds(e.target.value), 260);
  });
  document.getElementById("similar-book-select").addEventListener("change", async (e) => {
    state.selectedSeedBookId = Number(e.target.value);
    await loadSimilarForBook(state.selectedSeedBookId);
  });

  // Reader popover
  const trigger = document.getElementById("reader-trigger");
  const popover = document.getElementById("reader-popover");
  trigger.addEventListener("click", (e) => {
    e.stopPropagation();
    const opening = popover.hidden;
    popover.hidden = !opening;
    trigger.setAttribute("aria-expanded", String(opening));
  });
  document.addEventListener("click", (e) => {
    if (!popover.hidden && !popover.contains(e.target) && !trigger.contains(e.target)) {
      closePopover();
    }
  });

  // Register & Login modals
  document.getElementById("open-register-btn").addEventListener("click", () => {
    closePopover();
    renderRegisterGenrePills();
    document.getElementById("register-error").hidden = true;
    document.getElementById("register-modal").hidden = false;
  });
  document.getElementById("open-login-btn").addEventListener("click", () => {
    closePopover();
    document.getElementById("login-error").hidden = true;
    document.getElementById("login-modal").hidden = false;
  });

  document.getElementById("register-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const errEl = document.getElementById("register-error");
    errEl.hidden = true;
    try {
      const res = await api("/api/auth/register", {
        method: "POST",
        body: JSON.stringify({
          username: fd.get("username"),
          display_name: fd.get("display_name"),
          password: fd.get("password"),
          favorite_genres: Array.from(state.registerSelectedGenres),
        }),
      });
      state.user = res.user;
      localStorage.setItem("folio_user_id", String(res.user.user_id));
      document.getElementById("register-modal").hidden = true;
      e.target.reset();
      updateHeaderReader();
      showToast("Profile created — Cold-Start recommendations ready");
      await switchView("for-you");
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });

  document.getElementById("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const errEl = document.getElementById("login-error");
    errEl.hidden = true;
    try {
      const res = await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({
          username: fd.get("username"),
          password: fd.get("password"),
        }),
      });
      state.user = res.user;
      localStorage.setItem("folio_user_id", String(res.user.user_id));
      document.getElementById("login-modal").hidden = true;
      e.target.reset();
      updateHeaderReader();
      showToast(`Signed in as ${res.user.display_name.split("(")[0].trim()}`);
      await switchView("for-you");
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });

  document.getElementById("save-genres-btn").addEventListener("click", async () => {
    if (!state.user) return;
    const res = await api(`/api/user/${state.user.user_id}/genres`, {
      method: "PUT",
      body: JSON.stringify({ favorite_genres: Array.from(state.profileSelectedGenres) }),
    });
    state.user = res.user;
    updateHeaderReader();
    showToast("Preferences saved");
  });

  // Star hover preview
  document.addEventListener("mouseover", (e) => {
    const btn = e.target.closest(".star-btn");
    if (!btn) return;
    const group = btn.closest(".star-rater");
    const hoverVal = Number(btn.dataset.stars);
    group.querySelectorAll(".star-btn").forEach((s) => {
      s.classList.toggle("is-hovered", Number(s.dataset.stars) <= hoverVal);
    });
  });
  document.addEventListener("mouseout", (e) => {
    const group = e.target.closest(".star-rater");
    if (!group) return;
    group.querySelectorAll(".star-btn").forEach((s) => s.classList.remove("is-hovered"));
  });

  // Global delegated clicks
  document.addEventListener("click", async (e) => {
    const genreChip = e.target.closest("[data-foryou-genre]");
    if (genreChip) {
      state.forYouGenre = genreChip.dataset.foryouGenre;
      renderForYouGenreChips();
      await loadForYou();
      return;
    }

    const openBookBtn = e.target.closest("[data-open-book]");
    if (openBookBtn) {
      await openBookDrawer(Number(openBookBtn.dataset.openBook));
      return;
    }

    const findSimBtn = e.target.closest("[data-find-similar]");
    if (findSimBtn) {
      const bid = Number(findSimBtn.dataset.findSimilar);
      const book = state.bookCache.get(bid);
      closeBookDrawer();
      if (book) {
        document.getElementById("similar-search-input").value = book.title;
      }
      state.selectedSeedBookId = bid;
      await switchView("similar");
      await loadSimilarForBook(bid);
      return;
    }

    if (e.target.closest("[data-close-drawer]") || e.target.id === "book-drawer") {
      closeBookDrawer();
      return;
    }

    const demoBtn = e.target.closest("[data-switch-user]");
    if (demoBtn) {
      await selectUser(Number(demoBtn.dataset.switchUser));
      showToast(`Switched to ${state.user.display_name.split("(")[0].trim()}`);
      return;
    }

    const starBtn = e.target.closest("[data-rate-book]");
    if (starBtn && state.user) {
      const bookId = Number(starBtn.dataset.rateBook);
      const stars = Number(starBtn.dataset.stars);
      const res = await api(`/api/user/${state.user.user_id}/ratings`, {
        method: "POST",
        body: JSON.stringify({ book_id: bookId, rating: stars }),
      });
      state.user = res.user;
      updateHeaderReader();
      showToast(`Rated ${stars} stars — recommendations updated`);
      if (state.drawerBookId === bookId && state.bookCache.has(bookId)) {
        renderDrawerContent(state.bookCache.get(bookId));
      }
      await switchView(state.activeView);
      return;
    }

    const shelfBtn = e.target.closest("[data-toggle-shelf]");
    if (shelfBtn && state.user) {
      const bookId = Number(shelfBtn.dataset.toggleShelf);
      const res = await api(`/api/user/${state.user.user_id}/reading-list/${bookId}`, { method: "POST" });
      state.user = res.user;
      showToast(res.message);
      if (state.drawerBookId === bookId && state.bookCache.has(bookId)) {
        renderDrawerContent(state.bookCache.get(bookId));
      }
      await switchView(state.activeView);
      return;
    }

    const delBtn = e.target.closest("[data-delete-rating]");
    if (delBtn && state.user) {
      const bookId = Number(delBtn.dataset.deleteRating);
      const res = await api(`/api/user/${state.user.user_id}/ratings/${bookId}`, { method: "DELETE" });
      state.user = res.user;
      updateHeaderReader();
      showToast("Rating removed");
      await loadShelf();
      return;
    }

    const profPill = e.target.closest("[data-profile-genre]");
    if (profPill) {
      const g = profPill.dataset.profileGenre;
      if (state.profileSelectedGenres.has(g)) state.profileSelectedGenres.delete(g);
      else state.profileSelectedGenres.add(g);
      profPill.classList.toggle("is-selected");
      return;
    }

    const regPill = e.target.closest("[data-reg-genre]");
    if (regPill) {
      const g = regPill.dataset.regGenre;
      if (state.registerSelectedGenres.has(g)) state.registerSelectedGenres.delete(g);
      else state.registerSelectedGenres.add(g);
      regPill.classList.toggle("is-selected");
      return;
    }

    const zoomBtn = e.target.closest("[data-zoom-src]");
    if (zoomBtn) {
      document.getElementById("lightbox-img").src = zoomBtn.dataset.zoomSrc;
      document.getElementById("lightbox-caption").textContent = zoomBtn.dataset.zoomCaption;
      document.getElementById("lightbox-modal").hidden = false;
      return;
    }

    const closeBtn = e.target.closest("[data-close-modal]");
    if (closeBtn) {
      document.getElementById(closeBtn.dataset.closeModal).hidden = true;
      return;
    }
    if (e.target.classList.contains("modal-backdrop")) {
      e.target.hidden = true;
    }
  });

  // Keyboard shortcuts (Escape closes overlays, "/" jumps to catalog search)
  document.addEventListener("keydown", async (e) => {
    if (e.key === "Escape") {
      closePopover();
      closeBookDrawer();
      document.querySelectorAll(".modal-backdrop").forEach((m) => (m.hidden = true));
    } else if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      await switchView("browse");
      document.getElementById("browse-search-input").focus();
    }
  });
}

// ---------------------------------------------------------------------------
// App Bootstrap
// ---------------------------------------------------------------------------
async function init() {
  applyTheme(localStorage.getItem("folio_theme") || "light");
  bindEvents();
  const boot = await api("/api/bootstrap");
  state.genres = boot.genres;
  state.demoUsers = boot.demo_users;

  const totalCatalog = boot.dataset_stats?.enriched_catalog_books_count || boot.dataset_stats?.catalog_books_count || 1500;
  const browseLead = document.getElementById("browse-lead");
  if (browseLead) {
    browseLead.textContent = `Search across ${Number(totalCatalog).toLocaleString()} globally iconic books and modern bestsellers. Rate titles to refine your AI recommendations in real time.`;
  }

  renderForYouGenreChips();
  const genreOptions = `<option value="All Genres">All genres</option>${state.genres
    .map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`)
    .join("")}`;
  document.getElementById("browse-genre-filter").innerHTML = genreOptions;

  // Default to Laila (modern Growth, Finance & Science reader) if no saved user
  const savedUid = Number(localStorage.getItem("folio_user_id") || 0);
  const preferredDefault =
    boot.demo_users.find((u) => u.username === "demo_nonfiction")?.user_id ||
    boot.demo_users[0]?.user_id ||
    1;
  const initialUserId = savedUid || preferredDefault;
  try {
    await selectUser(initialUserId);
  } catch {
    if (boot.demo_users.length) {
      await selectUser(preferredDefault);
    }
  }
}

init().catch((err) => {
  console.error(err);
  showToast("Could not connect to recommendation server.");
});
