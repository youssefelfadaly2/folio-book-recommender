/* ==========================================================================
   Folio — Modern Client for AI Book Recommendation System
   Clean consumer reader default + 1-click Research Mode for defense demos,
   cookie-backed session auth, WCAG 2.2 keyboard focus & contrast controls.
   ========================================================================== */

const state = {
  demoMode: true,
  researchMode: false,
  genres: [],
  showAllGenres: false,
  demoUsers: [],
  user: null,
  sessionGen: 0,             // incremented on login/logout/demo switch to reject stale responses
  activeView: "for-you",
  algorithm: "hybrid",
  forYouGenre: "All Genres",
  forYouReqId: 0,
  exploreReqId: 0,
  shelfReqId: 0,
  similarReqId: 0,
  browseQuery: "",
  browseGenre: "All Genres",
  browseSort: "popular",
  browseOffset: 0,
  browseItems: [],
  browseHasMore: false,
  browseTotalMatches: 0,
  browseSeq: 0,
  similarMatches: [],
  selectedSeedBookId: 1,
  evalLoaded: false,
  profileSelectedGenres: new Set(),
  registerSelectedGenres: new Set(["Psychology & Self-Help", "Business & Economics", "Science Fiction"]),
  bookMeta: new Map(),       // immutable catalog metadata only
  bookPersonal: new Map(),   // transient per-view reason/score (cleared on user/algo/rating change)
  drawerBookId: null,
  drawerReturnFocusEl: null,
};

function bumpSession() {
  state.sessionGen += 1;
  state.forYouReqId += 1;
  state.exploreReqId += 1;
  state.shelfReqId += 1;
  state.similarReqId += 1;
  clearPersonalizedCache();
}

function isAnyDialogOpen() {
  const drawer = document.getElementById("book-drawer");
  if (drawer && !drawer.hidden) return true;
  const modals = document.querySelectorAll(".modal-backdrop");
  for (const m of modals) {
    if (!m.hidden) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// API, Formatting & Error Helpers
// ---------------------------------------------------------------------------
async function api(url, options = {}) {
  const res = await fetch(url, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = {};
  try {
    data = await res.json();
  } catch {
    data = {};
  }
  if (!res.ok) {
    const err = new Error(data.error || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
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

function formatYear(year) {
  const y = Number(year || 0);
  if (!Number.isFinite(y) || y === 0) return "";
  if (y < 0) return `${Math.abs(Math.round(y))} BCE`;
  return String(Math.round(y));
}

function formatVotes(n) {
  const num = Number(n || 0);
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M ratings`;
  if (num >= 1_000) return `${Math.round(num / 1_000)}k ratings`;
  return `${num} ratings`;
}

function showErrorBanner(msg) {
  const el = document.getElementById("error-banner");
  document.getElementById("error-banner-msg").textContent = msg;
  el.hidden = false;
}

function hideErrorBanner() {
  document.getElementById("error-banner").hidden = true;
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

function applyResearchMode(enabled, opts = { reload: true }) {
  state.researchMode = Boolean(enabled);
  localStorage.setItem("folio_research_mode", state.researchMode ? "1" : "0");

  const toggle = document.getElementById("research-mode-toggle");
  if (toggle) toggle.setAttribute("aria-checked", String(state.researchMode));

  document.querySelectorAll(".research-only").forEach((el) => {
    if (el.id === "demo-switcher-section") {
      el.hidden = !(state.researchMode && state.demoMode);
    } else {
      el.hidden = !state.researchMode;
    }
  });

  const readerActions = document.getElementById("reader-quick-actions");
  if (readerActions) readerActions.hidden = state.researchMode;

  // If leaving Research mode while on a research-only view, return to For you cleanly
  if (!state.researchMode) {
    if (state.algorithm !== "hybrid") {
      state.algorithm = "hybrid";
      syncAlgoButtons();
    }
    if (state.activeView === "results" || state.activeView === "similar") {
      if (opts.reload !== false) switchView("for-you");
      return;
    }
  }

  if (state.drawerBookId && state.bookMeta.has(state.drawerBookId)) {
    renderDrawerContent(state.bookMeta.get(state.drawerBookId));
  }

  if (opts.reload === false) return;

  if (state.activeView === "for-you" && state.user) {
    loadForYou({ preserveScroll: true });
  } else if (state.activeView === "explore" && state.user) {
    loadExplore({ preserveScroll: true });
  } else if (state.activeView === "similar") {
    loadSimilarForBook(state.selectedSeedBookId, { preserveScroll: true });
  }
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

function starSvg(size = 15) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
}

function solidStarSvg(size = 13) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
}

function bookmarkSvg(filled) {
  return `<svg width="13" height="13" viewBox="0 0 24 24" fill="${filled ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path></svg>`;
}

// ---------------------------------------------------------------------------
// Cover Art (Cloth Cover Visible Underneath + Multi-Tier Fallback) & Cache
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
  const src = imgEl.getAttribute("src") || "";
  if (!imgEl.dataset.triedFallback) {
    imgEl.dataset.triedFallback = "1";
    if (/\/\d+l\//.test(src)) {
      imgEl.src = src.replace(/(\d+)l\//, "$1m/");
      return;
    }
    if (src.includes("covers.openlibrary.org") && src.includes("-L.jpg")) {
      imgEl.src = src.replace("-L.jpg", "-M.jpg");
      return;
    }
  }
  // Remove broken img cleanly so the cloth cover underneath stays visible
  imgEl.remove();
};

function renderCoverArt(book) {
  const url = String(book.image_url || "");
  const title = book.title || "Untitled";
  const author = book.authors || "";
  const genre = book.primary_genre || "Book";
  const hasRealPhoto = url && !url.includes("nophoto");

  // Always render cloth cover underneath so books look good even while loading or offline
  const cloth = buildClothCoverHtml(title, author, genre);
  if (!hasRealPhoto) return cloth;
  return `${cloth}<img class="cover-img-layer" src="${escapeHtml(url)}" alt="Cover of ${escapeHtml(title)}" loading="lazy" onerror="window.handleCoverError(this)" />`;
}

function clearPersonalizedCache() {
  state.bookPersonal.clear();
}

function cacheBooks(books, storePersonalized = false) {
  (books || []).forEach((b) => {
    if (!b || b.book_id == null) return;
    const bid = Number(b.book_id);
    const meta = {
      book_id: bid,
      title: b.title,
      authors: b.authors,
      original_publication_year: b.original_publication_year,
      average_rating: b.average_rating,
      ratings_count: b.ratings_count,
      primary_genre: b.primary_genre,
      genres: b.genres,
      top_tags: b.top_tags,
      image_url: b.image_url,
    };
    const prev = state.bookMeta.get(bid) || {};
    state.bookMeta.set(bid, { ...prev, ...meta });

    if (storePersonalized) {
      state.bookPersonal.set(bid, {
        reason: b.reason || "",
        relative_score: b.relative_score ?? b.match_score ?? null,
        predicted_rating: b.predicted_rating ?? null,
        model_source: b.model_source || null,
      });
    }
  });
}

function renderStarRater(bookId, bookTitle, currentRating, size = 15) {
  const rated = Math.round(Number(currentRating || 0));
  const safeTitle = escapeHtml(bookTitle || "this book");
  let buttons = "";
  for (let s = 1; s <= 5; s++) {
    const filled = s <= rated ? " is-filled" : "";
    buttons += `<button type="button" class="star-btn${filled}" data-rate-book="${bookId}" data-stars="${s}" aria-pressed="${s === rated}" aria-label="Rate ${safeTitle} ${s} out of 5 stars" title="Rate ${s} stars">${starSvg(size)}</button>`;
  }
  return `<div class="star-rater" role="group" aria-label="Rating for ${safeTitle}${rated ? `, currently ${rated} of 5` : ""}" data-book-stars="${bookId}">${buttons}</div>`;
}

function formatScoreBadge(book, algoKey) {
  // Only show technical scores in Research mode; clearly distinguish CF star estimates from rank scores
  if (!state.researchMode) return null;
  if (algoKey === "tf_ncf" && book.predicted_rating != null) {
    return { text: `Neural est. ${Number(book.predicted_rating).toFixed(1)}/5`, kind: "est" };
  }
  if (algoKey === "svd" && book.predicted_rating != null) {
    return { text: `SVD est. ${Number(book.predicted_rating).toFixed(1)}/5`, kind: "est" };
  }
  if (algoKey === "hybrid" && book.predicted_rating != null) {
    return { text: `CF est. ${Number(book.predicted_rating).toFixed(1)}/5`, kind: "est" };
  }
  if (book.relative_score != null) {
    return { text: `Rank ${Math.round(book.relative_score)}%`, kind: "rank" };
  }
  return null;
}

function renderBookItem(book, opts = {}) {
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);
  const rawBadge = opts.badge || null;
  const badgeObj = typeof rawBadge === "string"
    ? (rawBadge ? { text: rawBadge, kind: "rank" } : null)
    : rawBadge;

  return `
    <article class="book-item" data-book-card="${bid}">
      <button type="button" class="book-cover-trigger" data-open-book="${bid}" aria-label="View details for ${title}">
        <div class="book-cover-frame">
          ${renderCoverArt(book)}
        </div>
      </button>
      ${badgeObj ? `<div class="book-badge-line"><span class="book-badge-pill${badgeObj.kind === "rank" ? " is-rank" : ""}">${escapeHtml(badgeObj.text)}</span></div>` : ""}
      <button type="button" class="book-title-btn" data-open-book="${bid}">
        <h3 class="book-title" title="${title}">${title}</h3>
      </button>
      <p class="book-author" title="${author}">${author}</p>
      <div class="book-meta-row">
        <span class="rating-pill" title="Catalog community average">${solidStarSvg(12)} ${avg}</span>
        <span class="genre-tag">${genre}</span>
      </div>
      <div class="book-actions">
        ${state.user ? renderStarRater(bid, book.title, userRating, 15) : ""}
        <div class="book-actions-row">
          ${state.user ? `
            <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}" aria-pressed="${isSaved}" aria-label="${isSaved ? "Remove from shelf" : "Save to shelf"}: ${title}">
              ${bookmarkSvg(isSaved)}
              <span>${isSaved ? "Saved" : "Save"}</span>
            </button>` : `<button type="button" class="shelf-btn" data-open-book="${bid}">Details</button>`}
        </div>
      </div>
    </article>
  `;
}

function renderSpotlightBook(book, algoKey) {
  const container = document.getElementById("featured-pick");
  if (!book) {
    container.innerHTML = `<div class="empty-state">No books match this genre filter yet. Select All genres to view your top picks.</div>`;
    return;
  }
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const yearStr = formatYear(book.original_publication_year);
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const votes = formatVotes(book.ratings_count);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);
  const ambientUrl = book.image_url && !String(book.image_url).includes("nophoto")
    ? `background-image:url('${escapeHtml(book.image_url)}')`
    : "";

  const scorePill = formatScoreBadge(book, algoKey);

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
          ${scorePill ? `<span class="match-pill">${escapeHtml(scorePill.text)}</span><span class="spotlight-tag">Top pick</span>` : `<span class="match-pill">Top pick</span>`}
        </div>
        <button type="button" class="spotlight-title-btn" data-open-book="${bid}">
          <h2 class="spotlight-title">${title}</h2>
        </button>
        <p class="spotlight-author">${author}${yearStr ? `, ${yearStr}` : ""}</p>
        <div class="spotlight-meta">
          <span class="rating-pill" title="Catalog community average">${solidStarSvg(13)} ${avg}</span>
          <span class="genre-tag">${escapeHtml(votes)}</span>
          <span class="genre-tag">${genre}</span>
        </div>
        ${book.reason ? `<p class="spotlight-reason">${escapeHtml(book.reason)}</p>` : ""}
        <div class="spotlight-actions">
          ${state.user ? renderStarRater(bid, book.title, userRating, 17) : ""}
          ${state.user ? `
            <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}" aria-pressed="${isSaved}">
              ${bookmarkSvg(isSaved)}
              <span>${isSaved ? "Saved" : "Save"}</span>
            </button>` : ""}
          <button type="button" class="btn btn-secondary" data-open-book="${bid}" style="padding:6px 13px;font-size:0.8rem">Details</button>
        </div>
      </div>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Slide-Over Book Detail Drawer (with Focus Trap, Return Focus & Scroll Lock)
// ---------------------------------------------------------------------------
async function openBookDrawer(bookId, triggerEl = null) {
  state.drawerReturnFocusEl = triggerEl || document.activeElement;
  let book = state.bookMeta.get(bookId);
  if (!book || !book.top_tags) {
    try {
      const res = await api(`/api/books/${bookId}`);
      cacheBooks([res.book], false);
      book = state.bookMeta.get(bookId);
    } catch {
      if (!book) return;
    }
  }
  state.drawerBookId = bookId;
  renderDrawerContent(book);
  const drawer = document.getElementById("book-drawer");
  drawer.hidden = false;
  document.body.style.overflow = "hidden";
  document.getElementById("drawer-close-btn")?.focus();
}

function renderDrawerContent(book) {
  const bid = book.book_id;
  const personal = state.bookPersonal.get(bid) || {};
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const yearStr = formatYear(book.original_publication_year);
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
      <p class="drawer-author">${author}${yearStr ? `, ${yearStr}` : ""}</p>
      <div class="drawer-stats-row">
        <span class="rating-pill" title="Catalog community average">${solidStarSvg(14)} ${avg} catalog avg</span>
        <span class="genre-tag">${escapeHtml(votes)}</span>
        ${state.researchMode && personal.predicted_rating != null ? `<span class="match-pill">${state.algorithm === "hybrid" ? "CF est." : state.algorithm === "svd" ? "SVD est." : "Neural est."} ${Number(personal.predicted_rating).toFixed(1)}/5</span>` : ""}
      </div>
    </div>

    <div class="drawer-body">
      ${personal.reason ? `<div class="drawer-reason-box"><strong>Why Folio picked this:</strong> ${escapeHtml(personal.reason)}</div>` : ""}

      ${state.user ? `
        <div class="drawer-rate-row">
          <span style="font-size:0.87rem;font-weight:600">${userRating ? `Your rating: ${userRating}/5` : "Rate this book"}</span>
          ${renderStarRater(bid, book.title, userRating, 19)}
        </div>
      ` : `<div class="drawer-reason-box">Sign in to rate this book and save it to your personal reading shelf.</div>`}

      <div class="drawer-actions">
        ${state.user ? `
          <button type="button" class="btn ${isSaved ? "btn-secondary" : "btn-primary"}" data-toggle-shelf="${bid}" aria-pressed="${isSaved}">
            ${bookmarkSvg(isSaved)}
            <span>${isSaved ? "Saved to shelf" : "Save to reading list"}</span>
          </button>` : `<button type="button" class="btn btn-primary" id="drawer-signin-btn">Sign in to save</button>`}
        ${state.researchMode ? `<button type="button" class="btn btn-secondary" data-find-similar="${bid}">Find similar books</button>` : ""}
      </div>

      ${genres.length ? `
        <div class="drawer-section">
          <h3>Genres</h3>
          <div class="pill-list">${genres.map((g) => `<span class="pill-static">${escapeHtml(g)}</span>`).join("")}</div>
        </div>
      ` : ""}

      ${tags.length ? `
        <div class="drawer-section">
          <h3>Topics and themes</h3>
          <div class="pill-list">${tags.map((t) => `<span class="pill-static">${escapeHtml(t.replaceAll("-", " "))}</span>`).join("")}</div>
        </div>
      ` : ""}
    </div>
  `;
}

function closeBookDrawer() {
  const drawer = document.getElementById("book-drawer");
  if (drawer.hidden) return;
  const closedBid = state.drawerBookId;
  drawer.hidden = true;
  document.body.style.overflow = "";
  state.drawerBookId = null;

  const target = state.drawerReturnFocusEl;
  state.drawerReturnFocusEl = null;

  if (target && target.isConnected && typeof target.focus === "function") {
    target.focus();
    return;
  }
  // If background list re-rendered while drawer was open, re-locate opener by book ID or active heading
  const activeSec = document.querySelector(".view.is-active");
  const fallbackOpener = closedBid != null && activeSec
    ? activeSec.querySelector(`[data-open-book="${closedBid}"]`)
    : null;
  if (fallbackOpener) {
    fallbackOpener.focus();
  } else {
    const heading = activeSec?.querySelector("h1");
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus();
    }
  }
}

// ---------------------------------------------------------------------------
// Header, Stage Track & Genre Chips
// ---------------------------------------------------------------------------
function updateHeaderReader() {
  const u = state.user;
  const logoutBtn = document.getElementById("logout-btn");
  if (!u) {
    document.getElementById("reader-avatar").textContent = "?";
    document.getElementById("reader-name").textContent = "Sign in";
    document.getElementById("reader-badge").textContent = "Guest visitor";
    if (logoutBtn) logoutBtn.hidden = true;
  } else {
    const firstName = u.display_name.split("(")[0].trim();
    document.getElementById("reader-avatar").textContent = firstName.charAt(0).toUpperCase();
    document.getElementById("reader-name").textContent = firstName;
    document.getElementById("reader-badge").textContent =
      u.ratings_count === 0 ? "New reader" : `${u.ratings_count} ratings`;
    if (logoutBtn) logoutBtn.hidden = false;
  }

  const demoList = document.getElementById("demo-user-list");
  demoList.innerHTML = state.demoUsers
    .map((du) => {
      const isCurrent = u && du.user_id === u.user_id;
      const parts = du.display_name.split("(");
      const cleanName = parts[0].trim();
      const subtitle = parts[1] ? parts[1].replace(")", "").trim() : du.username;
      const countText = isCurrent
        ? (u.ratings_count === 0 ? "Cold start" : `${u.ratings_count} ratings`)
        : du.stage;
      return `
        <button type="button" class="demo-option${isCurrent ? " is-current" : ""}" data-switch-demo="${escapeHtml(du.username)}">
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
  const label1 = document.getElementById("stage-1-label");
  if (label1) {
    label1.textContent = stage === "content_only" ? "Content only" : "Genre profile";
  }
  const normalized = stage === "content_only" ? "cold_start" : stage;
  const order = ["cold_start", "warm_up", "full_hybrid"];
  const activeIdx = normalized ? order.indexOf(normalized) : -1;
  document.querySelectorAll("#stage-track .stage-item").forEach((el) => {
    const idx = order.indexOf(el.dataset.stage);
    el.classList.remove("is-done", "is-current");
    if (activeIdx >= 0) {
      if (idx < activeIdx) el.classList.add("is-done");
      if (idx === activeIdx) el.classList.add("is-current");
    }
  });
}

function syncAlgoButtons() {
  document.querySelectorAll("#algo-selector .seg-btn").forEach((btn) => {
    const active = btn.dataset.algo === state.algorithm;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

function renderForYouGenreChips() {
  const featured = [
    "All Genres",
    "Psychology & Self-Help",
    "Business & Economics",
    "Science & Tech",
    "Fantasy",
    "Science Fiction",
    "Mystery & Thriller",
    "Biography & Memoir",
  ].filter((g) => g === "All Genres" || state.genres.includes(g));

  const extra = state.genres.filter((g) => !featured.includes(g));
  const list = state.showAllGenres ? [...featured, ...extra] : featured;

  const bar = document.getElementById("foryou-genre-chips");
  bar.classList.toggle("is-expanded", state.showAllGenres);
  bar.innerHTML =
    list
      .map((g) => {
        const active = state.forYouGenre === g;
        const label = g === "All Genres" ? "All genres" : g;
        return `<button type="button" class="genre-chip${active ? " is-active" : ""}" data-foryou-genre="${escapeHtml(g)}" aria-pressed="${active}">${escapeHtml(label)}</button>`;
      })
      .join("") +
    (extra.length
      ? `<button type="button" class="genre-chip" id="toggle-more-genres-btn" aria-expanded="${state.showAllGenres}">${state.showAllGenres ? "Show fewer" : `More (${extra.length})`}</button>`
      : "");
}

// ---------------------------------------------------------------------------
// View Loaders
// ---------------------------------------------------------------------------
async function loadForYou(opts = {}) {
  const scrollY = opts.preserveScroll ? window.scrollY : null;
  hideErrorBanner();

  const gen = state.sessionGen;
  const reqId = ++state.forYouReqId;

  if (!state.user) {
    updateStageTrack(null);
    document.getElementById("foryou-heading").textContent = "Personalized book discovery";
    document.getElementById("foryou-strategy").textContent = "Sign in or create a free reader account to receive personalized recommendations, rate books, and save a reading list.";
    document.getElementById("cold-start-callout").hidden = true;
    document.getElementById("featured-pick").innerHTML = `
      <div class="empty-state" style="border:none;padding:12px">
        <p style="margin:0 0 14px 0"><strong>You are currently signed out.</strong> Sign in to view your personal recommendations, or browse all books publicly in the Catalog.</p>
        <div class="inline-btn-row">
          <button type="button" class="btn btn-primary" id="signedout-login-btn">Sign in</button>
          <button type="button" class="btn btn-secondary" id="signedout-register-btn">Create account</button>
        </div>
      </div>`;
    document.getElementById("foryou-grid").innerHTML = "";
    document.getElementById("foryou-count").textContent = "";
    return;
  }

  const reqUid = state.user.user_id;
  const reqAlgo = state.algorithm;
  const reqGenre = state.forYouGenre;

  try {
    const params = new URLSearchParams({
      algorithm: reqAlgo,
      genre: reqGenre,
      limit: "16",
    });
    const data = await api(`/api/recommendations?${params}`);

    // P0.1 Guard: ignore delayed responses from an older session, reader, algorithm, or filter
    if (
      gen !== state.sessionGen ||
      reqId !== state.forYouReqId ||
      !state.user ||
      state.user.user_id !== reqUid ||
      state.algorithm !== reqAlgo ||
      state.forYouGenre !== reqGenre
    ) {
      return;
    }

    state.user = data.user;
    clearPersonalizedCache();
    cacheBooks(data.books, true);
    updateHeaderReader();

    const firstName = state.user.display_name.split("(")[0].trim();
    const hasGenres = (state.user.favorite_genres || []).length > 0;
    document.getElementById("foryou-heading").textContent = `Picked for ${firstName}`;
    document.getElementById("foryou-strategy").textContent = state.researchMode
      ? data.strategy_note
      : state.user.ratings_count === 0
        ? (hasGenres
          ? "Tailored from your chosen favorite genres. Rate a few books to refine your recommendations."
          : "Well-rated picks across the catalog. Choose favorite genres or rate books to personalize.")
        : "Personalized picks tailored from your book ratings and reading preferences.";

    updateStageTrack(state.user.ai_mode.stage);
    const callout = document.getElementById("cold-start-callout");
    callout.hidden = state.user.ratings_count > 0;
    if (!callout.hidden) {
      callout.innerHTML = hasGenres
        ? `<p><strong>New reader mode.</strong> These picks come from your chosen favorite genres. Rate any book you have read to personalize your shelf further.</p>`
        : `<p><strong>New reader mode.</strong> Showing top-rated catalog picks. Choose favorite genres on My shelf or rate any book to personalize.</p>`;
    }

    const [topPick, ...rest] = data.books;
    renderSpotlightBook(topPick, reqAlgo);

    const countEl = document.getElementById("foryou-count");
    countEl.textContent = rest.length ? `${rest.length} titles` : "";

    const grid = document.getElementById("foryou-grid");
    if (!rest.length) {
      grid.innerHTML = `<div class="empty-state">No additional titles for this filter.</div>`;
    } else {
      grid.innerHTML = rest
        .map((b) => renderBookItem(b, { badge: formatScoreBadge(b, reqAlgo) }))
        .join("");
    }
    if (scrollY !== null) window.scrollTo({ top: scrollY, behavior: "instant" });
  } catch (err) {
    if (gen !== state.sessionGen || reqId !== state.forYouReqId) return;
    showErrorBanner(err.message);
  }
}

function rerenderBrowseCardsInPlace() {
  const grid = document.getElementById("browse-grid");
  if (!state.browseItems.length) {
    grid.innerHTML = `<div class="empty-state">No books matched your search. Try an author name or broader term.</div>`;
  } else {
    grid.innerHTML = state.browseItems
      .map((b) => {
        const r = state.user?.ratings_map?.[String(b.book_id)];
        return renderBookItem(b, { badge: r ? { text: `Rated ${r}/5`, kind: "est" } : null });
      })
      .join("");
  }
  document.getElementById("browse-total-note").textContent =
    `Showing ${state.browseItems.length} of ${state.browseTotalMatches.toLocaleString()} matching books`;
  document.getElementById("browse-load-more-wrap").hidden = !state.browseHasMore;
}

async function loadBrowse(append = false) {
  hideErrorBanner();
  const seq = ++state.browseSeq;
  if (!append) {
    state.browseOffset = 0;
    state.browseItems = [];
  }
  try {
    const params = new URLSearchParams({
      q: state.browseQuery,
      genre: state.browseGenre,
      sort: state.browseSort,
      limit: "25",
      offset: String(state.browseOffset),
    });
    const data = await api(`/api/books/search?${params}`);
    if (seq !== state.browseSeq) return; // guard against late out-of-order responses

    cacheBooks(data.books, false);
    state.browseItems = append ? [...state.browseItems, ...data.books] : data.books;
    state.browseOffset = state.browseItems.length;
    state.browseHasMore = Boolean(data.has_more);
    state.browseTotalMatches = Number(data.total_matches || 0);

    const statusEl = document.getElementById("browse-status");
    if (state.browseQuery.trim()) {
      statusEl.textContent = `Results for "${state.browseQuery.trim()}"`;
    } else if (state.browseGenre !== "All Genres") {
      statusEl.textContent = `${state.browseGenre} books`;
    } else {
      statusEl.textContent = state.browseSort === "newest" ? "Newest books in catalog" : state.browseSort === "rating" ? "Highest rated books" : "Most-read books";
    }
    rerenderBrowseCardsInPlace();
  } catch (err) {
    if (seq !== state.browseSeq) return;
    showErrorBanner(err.message);
  }
}

async function searchSimilarSeeds(query) {
  const reqId = ++state.similarReqId;
  try {
    const data = await api(`/api/books/search?q=${encodeURIComponent(query)}&limit=20`);
    if (reqId !== state.similarReqId) return;
    cacheBooks(data.books, false);
    state.similarMatches = data.books;
    const select = document.getElementById("similar-book-select");
    if (!data.books.length) {
      select.innerHTML = `<option value="">No matching books found</option>`;
      document.getElementById("seed-book-panel").innerHTML = `<div class="empty-state">No catalog book matched "${escapeHtml(query)}". Try another title or author.</div>`;
      document.getElementById("similar-grid").innerHTML = "";
      return;
    }
    select.innerHTML = data.books
      .map((b) => `<option value="${b.book_id}">${escapeHtml(b.title)} — ${escapeHtml(b.authors)}</option>`)
      .join("");
    state.selectedSeedBookId = data.books[0].book_id;
    await loadSimilarForBook(state.selectedSeedBookId);
  } catch (err) {
    if (reqId !== state.similarReqId) return;
    showErrorBanner(err.message);
  }
}

async function loadSimilarForBook(bookId, opts = {}) {
  if (!bookId) return;
  const scrollY = opts.preserveScroll ? window.scrollY : null;
  const reqId = ++state.similarReqId;
  hideErrorBanner();
  try {
    const data = await api(`/api/books/${bookId}/similar?limit=10`);
    if (reqId !== state.similarReqId) return;
    cacheBooks([data.seed, ...data.books], false);
    const s = data.seed;
    const yearStr = formatYear(s.original_publication_year);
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
          <p class="spotlight-author">${escapeHtml(s.authors)}${yearStr ? `, ${yearStr}` : ""}</p>
          <div class="spotlight-meta">
            <span class="rating-pill">${solidStarSvg(13)} ${Number(s.average_rating).toFixed(2)}</span>
            <span class="genre-tag">${escapeHtml(genresClean || s.primary_genre)}</span>
          </div>
          ${s.top_tags ? `<p class="seed-tags"><strong>Themes:</strong> ${escapeHtml(s.top_tags)}</p>` : ""}
        </div>
      </div>
    `;

    const grid = document.getElementById("similar-grid");
    grid.innerHTML = data.books
      .map((b) => renderBookItem(b, { badge: state.researchMode ? { text: `Similarity ${Math.round(b.similarity_pct)}%`, kind: "rank" } : null }))
      .join("");
    if (scrollY !== null) window.scrollTo({ top: scrollY, behavior: "instant" });
  } catch (err) {
    if (reqId !== state.similarReqId) return;
    showErrorBanner(err.message);
  }
}

async function loadExplore(opts = {}) {
  const scrollY = opts.preserveScroll ? window.scrollY : null;
  hideErrorBanner();
  const gen = state.sessionGen;
  const reqId = ++state.exploreReqId;

  if (!state.user) {
    document.getElementById("genre-bridge-bar").innerHTML = "";
    document.getElementById("explore-grid").innerHTML = `<div class="empty-state">Sign in to discover acclaimed books outside your current reading genres.</div>`;
    return;
  }
  const reqUid = state.user.user_id;
  try {
    const data = await api(`/api/explore?limit=10`);
    if (gen !== state.sessionGen || reqId !== state.exploreReqId || !state.user || state.user.user_id !== reqUid) return;

    cacheBooks(data.books, true);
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
        <p class="bridge-label">New genres introduced for you</p>
        <div class="pill-list">${freshHtml}</div>
      </div>
    `;

    const grid = document.getElementById("explore-grid");
    if (!data.books.length) {
      grid.innerHTML = `<div class="empty-state">You have explored every primary genre in the catalog.</div>`;
    } else {
      grid.innerHTML = data.books
        .map((b) => renderBookItem(b, { badge: state.researchMode ? { text: `Bridge ${Math.round(b.bridge_score)}%`, kind: "rank" } : { text: b.primary_genre, kind: "rank" } }))
        .join("");
    }
    if (scrollY !== null) window.scrollTo({ top: scrollY, behavior: "instant" });
  } catch (err) {
    if (gen !== state.sessionGen || reqId !== state.exploreReqId) return;
    showErrorBanner(err.message);
  }
}

async function loadShelf(opts = {}) {
  const scrollY = opts.preserveScroll ? window.scrollY : null;
  hideErrorBanner();
  const gen = state.sessionGen;
  const reqId = ++state.shelfReqId;
  const genreActions = document.getElementById("shelf-genre-actions");

  if (!state.user) {
    if (genreActions) genreActions.hidden = true;
    document.getElementById("shelf-heading").textContent = "Your reading shelf";
    document.getElementById("profile-genre-pills").innerHTML = `<p class="muted-note">Sign in to manage your favorite genres and personal shelf.</p>`;
    document.getElementById("reading-list-container").innerHTML = "";
    document.getElementById("genre-breakdown-bars").innerHTML = "";
    document.getElementById("ratings-history-list").innerHTML = "";
    document.getElementById("rated-books-count").textContent = "";
    return;
  }
  if (genreActions) genreActions.hidden = false;
  const reqUid = state.user.user_id;
  try {
    const data = await api(`/api/user/${reqUid}`);
    if (gen !== state.sessionGen || reqId !== state.shelfReqId || !state.user || state.user.user_id !== reqUid) return;

    state.user = data.user;
    updateHeaderReader();

    document.getElementById("shelf-heading").textContent = `${state.user.display_name.split("(")[0].trim()}'s reading shelf`;

    state.profileSelectedGenres = new Set(state.user.favorite_genres || []);
    const pillWrap = document.getElementById("profile-genre-pills");
    pillWrap.innerHTML = state.genres
      .map(
        (g) =>
          `<button type="button" class="genre-toggle${state.profileSelectedGenres.has(g) ? " is-selected" : ""}" data-profile-genre="${escapeHtml(g)}" aria-pressed="${state.profileSelectedGenres.has(g)}">${escapeHtml(g)}</button>`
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
      histWrap.innerHTML = `<p class="muted-note">No books rated yet. Rate a book from For you or Catalog to personalize recommendations.</p>`;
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
              ${renderStarRater(r.book_id, r.title, r.rating, 14)}
              <button type="button" class="remove-btn" data-delete-rating="${r.book_id}">Remove</button>
            </div>
          </div>`
        )
        .join("");
    }
    if (scrollY !== null) window.scrollTo({ top: scrollY, behavior: "instant" });
  } catch (err) {
    if (gen !== state.sessionGen || reqId !== state.shelfReqId) return;
    showErrorBanner(err.message);
  }
}

async function loadEvaluation() {
  if (state.evalLoaded) return;
  hideErrorBanner();
  try {
    const data = await api("/api/evaluation");
    const unavailEl = document.getElementById("eval-unavailable");
    const contentWrap = document.getElementById("eval-content-wrap");
    if (data.available === false) {
      if (unavailEl) unavailEl.hidden = false;
      if (contentWrap) contentWrap.hidden = true;
      return;
    }
    if (unavailEl) unavailEl.hidden = true;
    if (contentWrap) contentWrap.hidden = false;

    const stats = data.dataset_stats || {};
    const ev = data.evaluation || {};

    const totalCatalog = stats.enriched_catalog_books_count || stats.catalog_books_count || 1497;
    const kpiEl = document.getElementById("eval-kpi-strip");
    kpiEl.innerHTML = `
      <div class="kpi-cell"><span class="kpi-value">${Number(totalCatalog).toLocaleString()}</span><span class="kpi-label">Curated serving catalog</span></div>
      <div class="kpi-cell"><span class="kpi-value">${Number(stats.train_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Training ratings (80%)</span></div>
      <div class="kpi-cell"><span class="kpi-value">${Number(stats.test_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Held-out test ratings (20%)</span></div>
      <div class="kpi-cell"><span class="kpi-value">${stats.matrix_sparsity_pct || 0}%</span><span class="kpi-label">Interaction matrix sparsity</span></div>
    `;

    const proto = ev.evaluation_protocol || {};
    const candRange = proto.unseen_candidates_min && proto.unseen_candidates_max
      ? `${proto.unseen_candidates_min.toLocaleString()}–${proto.unseen_candidates_max.toLocaleString()} unseen/reader`
      : `unseen titles from ${proto.cf_pool_size || 1385}-book CF catalog`;
    document.getElementById("eval-protocol-note").textContent =
      `Top-${proto.top_k || 10}, ${proto.ranking_users_sampled || 400} readers (${candRange})`;

    const modelsObj = ev.models || {};
    const ratingEstObj = ev.rating_estimators || {};
    const entries = Object.entries(modelsObj);
    if (entries.length) {
      const allRmses = [
        ...entries.map(([, m]) => m.rmse),
        ...(ratingEstObj["User + Item Biases"] ? [ratingEstObj["User + Item Biases"].rmse] : []),
      ];
      const allMaes = [
        ...entries.map(([, m]) => m.mae),
        ...(ratingEstObj["User + Item Biases"] ? [ratingEstObj["User + Item Biases"].mae] : []),
      ];
      const minRmse = Math.min(...allRmses);
      const minMae = Math.min(...allMaes);
      const maxP10 = Math.max(...entries.map(([, m]) => m.precision_at_10));
      const maxR10 = Math.max(...entries.map(([, m]) => m.recall_at_10));
      const maxN10 = Math.max(...entries.map(([, m]) => m.ndcg_at_10));
      const maxCov = Math.max(...entries.map(([, m]) => m.catalog_coverage_pct));

      const orderedRows = [];
      for (const [name, m] of entries) {
        orderedRows.push({ name, m, ratingOnly: false });
        if (name === "Popularity Baseline" && ratingEstObj["User + Item Biases"]) {
          orderedRows.push({ name: "User + Item Biases (control)", m: ratingEstObj["User + Item Biases"], ratingOnly: true });
        }
      }

      const tbody = document.querySelector("#eval-metrics-table tbody");
      tbody.innerHTML = orderedRows
        .map(({ name, m, ratingOnly }) => {
          const isHybrid = name.toLowerCase().includes("hybrid");
          if (ratingOnly) {
            return `
              <tr>
                <td>${escapeHtml(name)}</td>
                <td class="num${m.rmse === minRmse ? " is-best" : ""}">${m.rmse.toFixed(4)}</td>
                <td class="num${m.mae === minMae ? " is-best" : ""}">${m.mae.toFixed(4)}</td>
                <td class="num">—</td>
                <td class="num">—</td>
                <td class="num">—</td>
                <td class="num">—</td>
                <td class="num">—</td>
              </tr>`;
          }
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

    // 2-row offline warm-profile simulation comparison (without user-ID lookup)
    const warmObj = ev.warm_profile_simulation_k10 || null;
    const warmPanel = document.getElementById("eval-warm-panel");
    if (warmObj && warmPanel) {
      const warmEntries = Object.entries(warmObj);
      if (warmEntries.length) {
        warmPanel.hidden = false;
        document.querySelector("#eval-warm-table tbody").innerHTML = warmEntries
          .map(([label, r]) => `
            <tr class="${label.toLowerCase().includes("hybrid") ? "is-hybrid" : ""}">
              <td>${escapeHtml(label)}</td>
              <td class="num">${Number(r.precision).toFixed(4)}</td>
              <td class="num">${Number(r.recall).toFixed(4)}</td>
              <td class="num">${Number(r.ndcg).toFixed(4)}</td>
              <td class="num">${Number(r.coverage_pct).toFixed(1)}%</td>
              <td class="num">${Number(r.avg_genres).toFixed(2)}</td>
            </tr>`)
          .join("");
      }
    }

    const bench = data.research_benchmarks || {};
    const researchGrid = document.getElementById("eval-research-grid");
    const topkRows = bench.topk_sensitivity?.hybrid || ev.topk_sensitivity?.hybrid_offline || [];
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
            <td class="num">${Number(r.p50_ms ?? r.median_ms ?? r.mean_ms).toFixed(1)}</td>
            <td class="num">${Number(r.p95_ms).toFixed(1)}</td>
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
  } catch (err) {
    showErrorBanner(err.message);
  }
}

// ---------------------------------------------------------------------------
// View Navigation & Session Switching
// ---------------------------------------------------------------------------
async function switchView(viewName, opts = {}) {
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
  if (!opts.preserveScroll) {
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  if (viewName === "for-you") await loadForYou(opts);
  else if (viewName === "browse") {
    if (opts.keepBrowsePage && state.browseItems.length) {
      rerenderBrowseCardsInPlace();
    } else {
      await loadBrowse(false);
    }
  } else if (viewName === "similar") {
    if (opts.seedBookId) {
      state.selectedSeedBookId = opts.seedBookId;
      await loadSimilarForBook(opts.seedBookId, opts);
    } else if (!state.similarMatches.length) {
      await searchSimilarSeeds(document.getElementById("similar-search-input").value || "Atomic Habits");
    } else {
      await loadSimilarForBook(state.selectedSeedBookId, opts);
    }
  } else if (viewName === "explore") await loadExplore(opts);
  else if (viewName === "shelf") await loadShelf(opts);
  else if (viewName === "results") await loadEvaluation();
}

async function switchDemoReader(username) {
  bumpSession();
  const gen = state.sessionGen;
  try {
    const res = await api("/api/demo/switch", {
      method: "POST",
      body: JSON.stringify({ username }),
    });
    if (gen !== state.sessionGen) return;
    state.user = res.user;
    clearPersonalizedCache();
    updateHeaderReader();
    closePopover();
    showToast(`Switched to ${state.user.display_name.split("(")[0].trim()}`);
    await switchView(state.activeView);
  } catch (err) {
    if (gen !== state.sessionGen) return;
    showErrorBanner(err.message);
  }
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
        `<button type="button" class="genre-toggle${state.registerSelectedGenres.has(g) ? " is-selected" : ""}" data-reg-genre="${escapeHtml(g)}" aria-pressed="${state.registerSelectedGenres.has(g)}">${escapeHtml(g)}</button>`
    )
    .join("");
}

function openRegisterModal() {
  closePopover();
  renderRegisterGenrePills();
  document.getElementById("register-error").hidden = true;
  document.getElementById("register-modal").hidden = false;
}

function openLoginModal() {
  closePopover();
  document.getElementById("login-error").hidden = true;
  document.getElementById("login-modal").hidden = false;
}

function bindEvents() {
  // Theme switcher
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
  });

  // Research mode toggle
  document.getElementById("research-mode-toggle").addEventListener("click", () => {
    applyResearchMode(!state.researchMode);
    showToast(state.researchMode ? "Research mode enabled" : "Research mode hidden");
  });

  // Quick reader hero actions
  document.getElementById("hero-edit-genres-btn").addEventListener("click", () => switchView("shelf"));
  document.getElementById("hero-try-new-genre-btn").addEventListener("click", () => switchView("explore"));
  document.getElementById("error-retry-btn").addEventListener("click", () => switchView(state.activeView));

  // Quick search button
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
      clearPersonalizedCache();
      syncAlgoButtons();
      await loadForYou({ preserveScroll: true });
    });
  });

  // Browse search, genre filter, sort & load more
  let searchTimer = null;
  document.getElementById("browse-search-input").addEventListener("input", (e) => {
    state.browseQuery = e.target.value;
    state.browseSeq += 1; // immediately invalidate any in-flight older browse request
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadBrowse(false), 220);
  });
  document.getElementById("browse-genre-filter").addEventListener("change", async (e) => {
    state.browseGenre = e.target.value;
    await loadBrowse(false);
  });
  document.getElementById("browse-sort-select").addEventListener("change", async (e) => {
    state.browseSort = e.target.value;
    await loadBrowse(false);
  });
  document.getElementById("browse-load-more-btn").addEventListener("click", () => loadBrowse(true));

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

  // Register, Login & Logout
  document.getElementById("open-register-btn").addEventListener("click", openRegisterModal);
  document.getElementById("open-login-btn").addEventListener("click", openLoginModal);
  document.getElementById("logout-btn").addEventListener("click", async () => {
    bumpSession();
    const gen = state.sessionGen;
    state.user = null;
    updateStageTrack(null);
    closeBookDrawer();
    closePopover();
    updateHeaderReader();
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {
      // keep signed-out UI even if network hiccups
    }
    if (gen !== state.sessionGen) return;
    showToast("Signed out");
    await switchView("for-you");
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
      bumpSession();
      state.user = res.user;
      document.getElementById("register-modal").hidden = true;
      e.target.reset();
      updateHeaderReader();
      showToast("Account created — welcome to Folio");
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
      bumpSession();
      state.user = res.user;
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
    const gen = state.sessionGen;
    const reqUid = state.user.user_id;
    try {
      const res = await api(`/api/user/${reqUid}/genres`, {
        method: "PUT",
        body: JSON.stringify({ favorite_genres: Array.from(state.profileSelectedGenres) }),
      });
      if (gen !== state.sessionGen || !state.user || state.user.user_id !== reqUid) return;
      state.user = res.user;
      clearPersonalizedCache();
      updateHeaderReader();
      showToast("Preferences saved");
    } catch (err) {
      if (gen !== state.sessionGen) return;
      showErrorBanner(err.message);
    }
  });

  document.getElementById("clear-genres-btn").addEventListener("click", () => {
    state.profileSelectedGenres.clear();
    document.querySelectorAll("[data-profile-genre]").forEach((btn) => {
      btn.classList.remove("is-selected");
      btn.setAttribute("aria-pressed", "false");
    });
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
    if (e.target.id === "signedout-login-btn" || e.target.id === "drawer-signin-btn") {
      closeBookDrawer();
      openLoginModal();
      return;
    }
    if (e.target.id === "signedout-register-btn") {
      openRegisterModal();
      return;
    }
    if (e.target.id === "toggle-more-genres-btn") {
      state.showAllGenres = !state.showAllGenres;
      renderForYouGenreChips();
      return;
    }

    const genreChip = e.target.closest("[data-foryou-genre]");
    if (genreChip) {
      state.forYouGenre = genreChip.dataset.foryouGenre;
      renderForYouGenreChips();
      await loadForYou({ preserveScroll: true });
      return;
    }

    const openBookBtn = e.target.closest("[data-open-book]");
    if (openBookBtn) {
      await openBookDrawer(Number(openBookBtn.dataset.openBook), openBookBtn);
      return;
    }

    const findSimBtn = e.target.closest("[data-find-similar]");
    if (findSimBtn && state.researchMode) {
      const bid = Number(findSimBtn.dataset.findSimilar);
      const book = state.bookMeta.get(bid);
      closeBookDrawer();
      if (book) {
        document.getElementById("similar-search-input").value = book.title;
        const select = document.getElementById("similar-book-select");
        select.innerHTML = `<option value="${book.book_id}">${escapeHtml(book.title)} — ${escapeHtml(book.authors)}</option>`;
        state.similarMatches = [book];
      }
      await switchView("similar", { seedBookId: bid });
      return;
    }

    if (e.target.closest("[data-close-drawer]") || e.target.id === "book-drawer") {
      closeBookDrawer();
      return;
    }

    const demoBtn = e.target.closest("[data-switch-demo]");
    if (demoBtn) {
      await switchDemoReader(demoBtn.dataset.switchDemo);
      return;
    }

    const starBtn = e.target.closest("[data-rate-book]");
    if (starBtn && state.user) {
      const bookId = Number(starBtn.dataset.rateBook);
      const stars = Number(starBtn.dataset.stars);
      const inDrawer = Boolean(starBtn.closest("#book-drawer"));
      const gen = state.sessionGen;
      const reqUid = state.user.user_id;
      starBtn.disabled = true;
      try {
        const res = await api(`/api/user/${reqUid}/ratings`, {
          method: "POST",
          body: JSON.stringify({ book_id: bookId, rating: stars }),
        });
        if (gen !== state.sessionGen || !state.user || state.user.user_id !== reqUid) return;
        state.user = res.user;
        clearPersonalizedCache();
        updateHeaderReader();
        showToast(`Rated ${stars} stars — recommendations updated`);
        if (state.drawerBookId === bookId && state.bookMeta.has(bookId)) {
          renderDrawerContent(state.bookMeta.get(bookId));
          if (inDrawer) {
            document.querySelector(`#book-drawer [data-rate-book="${bookId}"][data-stars="${stars}"]`)?.focus();
          }
        }
        await switchView(state.activeView, { preserveScroll: true, keepBrowsePage: true });
        if (!inDrawer) {
          const matchingStar = document.querySelector(`.view.is-active [data-rate-book="${bookId}"][data-stars="${stars}"]`);
          if (matchingStar) matchingStar.focus();
          else {
            const h1 = document.querySelector(".view.is-active h1");
            if (h1) {
              h1.setAttribute("tabindex", "-1");
              h1.focus();
            }
          }
        }
      } catch (err) {
        if (gen !== state.sessionGen) return;
        showErrorBanner(err.message);
      } finally {
        starBtn.disabled = false;
      }
      return;
    }

    const shelfBtn = e.target.closest("[data-toggle-shelf]");
    if (shelfBtn && state.user) {
      const bookId = Number(shelfBtn.dataset.toggleShelf);
      const inDrawer = Boolean(shelfBtn.closest("#book-drawer"));
      const gen = state.sessionGen;
      const reqUid = state.user.user_id;
      shelfBtn.disabled = true;
      try {
        const res = await api(`/api/user/${reqUid}/reading-list/${bookId}`, { method: "POST" });
        if (gen !== state.sessionGen || !state.user || state.user.user_id !== reqUid) return;
        state.user = res.user;
        showToast(res.message);
        if (state.drawerBookId === bookId && state.bookMeta.has(bookId)) {
          renderDrawerContent(state.bookMeta.get(bookId));
          if (inDrawer) {
            document.querySelector(`#book-drawer [data-toggle-shelf="${bookId}"]`)?.focus();
          }
        }
        await switchView(state.activeView, { preserveScroll: true, keepBrowsePage: true });
        if (!inDrawer) {
          document.querySelector(`.view.is-active [data-toggle-shelf="${bookId}"]`)?.focus();
        }
      } catch (err) {
        if (gen !== state.sessionGen) return;
        showErrorBanner(err.message);
      } finally {
        shelfBtn.disabled = false;
      }
      return;
    }

    const delBtn = e.target.closest("[data-delete-rating]");
    if (delBtn && state.user) {
      const bookId = Number(delBtn.dataset.deleteRating);
      const gen = state.sessionGen;
      const reqUid = state.user.user_id;
      delBtn.disabled = true;
      try {
        const res = await api(`/api/user/${reqUid}/ratings/${bookId}`, { method: "DELETE" });
        if (gen !== state.sessionGen || !state.user || state.user.user_id !== reqUid) return;
        state.user = res.user;
        clearPersonalizedCache();
        updateHeaderReader();
        showToast("Rating removed");
        await loadShelf({ preserveScroll: true });
        const nextBtn = document.querySelector("#ratings-history-list [data-delete-rating]") || document.getElementById("shelf-heading");
        if (nextBtn) {
          if (nextBtn.tagName === "H1") nextBtn.setAttribute("tabindex", "-1");
          nextBtn.focus();
        }
      } catch (err) {
        if (gen !== state.sessionGen) return;
        showErrorBanner(err.message);
      } finally {
        delBtn.disabled = false;
      }
      return;
    }

    const profPill = e.target.closest("[data-profile-genre]");
    if (profPill) {
      const g = profPill.dataset.profileGenre;
      if (state.profileSelectedGenres.has(g)) state.profileSelectedGenres.delete(g);
      else state.profileSelectedGenres.add(g);
      const selected = state.profileSelectedGenres.has(g);
      profPill.classList.toggle("is-selected", selected);
      profPill.setAttribute("aria-pressed", String(selected));
      return;
    }

    const regPill = e.target.closest("[data-reg-genre]");
    if (regPill) {
      const g = regPill.dataset.regGenre;
      if (state.registerSelectedGenres.has(g)) state.registerSelectedGenres.delete(g);
      else state.registerSelectedGenres.add(g);
      const selected = state.registerSelectedGenres.has(g);
      regPill.classList.toggle("is-selected", selected);
      regPill.setAttribute("aria-pressed", String(selected));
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

  // Keyboard navigation: Escape closes dialogs, Focus Trap in Book Drawer, / or Ctrl+K jumps to Search (blocked while modal/drawer is open)
  document.addEventListener("keydown", async (e) => {
    const drawer = document.getElementById("book-drawer");
    if (e.key === "Tab" && !drawer.hidden) {
      const focusables = drawer.querySelectorAll('button:not([disabled]), [href], input, select, [tabindex]:not([tabindex="-1"])');
      if (focusables.length) {
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
      return;
    }

    if (e.key === "Escape") {
      closePopover();
      closeBookDrawer();
      document.querySelectorAll(".modal-backdrop").forEach((m) => (m.hidden = true));
      return;
    }

    // Block background search shortcuts whenever any modal or drawer is open
    if (isAnyDialogOpen()) return;

    const isInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "");
    if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") || (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !isInput)) {
      e.preventDefault();
      await switchView("browse");
      document.getElementById("browse-search-input").focus();
    }
  });
}

// ---------------------------------------------------------------------------
// App Bootstrap (Reads Authenticated Session Strictly From /api/me)
// ---------------------------------------------------------------------------
async function init() {
  applyTheme(localStorage.getItem("folio_theme") || "light");
  bindEvents();

  const [boot, me] = await Promise.all([api("/api/bootstrap"), api("/api/me")]);
  state.demoMode = Boolean(boot.demo_mode);
  state.genres = boot.genres || [];
  state.demoUsers = boot.demo_users || [];
  state.user = me.user || null;

  const totalCatalog = boot.dataset_stats?.enriched_catalog_books_count || boot.dataset_stats?.catalog_books_count || 1497;
  const browseLead = document.getElementById("browse-lead");
  if (browseLead) {
    browseLead.textContent = `Search across ${Number(totalCatalog).toLocaleString()} widely read books and contemporary bestsellers. Rate titles to personalize your shelf.`;
  }

  renderForYouGenreChips();
  const genreOptions = `<option value="All Genres">All genres</option>${state.genres
    .map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`)
    .join("")}`;
  document.getElementById("browse-genre-filter").innerHTML = genreOptions;

  // Default Research Mode = OFF (clean consumer book app); restore without duplicate initial fetch
  const savedResearch = localStorage.getItem("folio_research_mode") === "1";
  applyResearchMode(savedResearch, { reload: false });
  updateHeaderReader();
  await switchView("for-you");
}

init().catch((err) => {
  console.error(err);
  showErrorBanner("Could not connect to Folio recommendation server.");
});
