/* ==========================================================================
   Folio — Interactive Client for AI Book Recommendation Thesis Prototype
   ========================================================================== */

const FALLBACK_COVER =
  "https://s.gr-assets.com/assets/nophoto/book/111x148-bcc042a9c91a29c1d680899eff700a03.png";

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
  registerSelectedGenres: new Set(["Fantasy", "Science Fiction"]),
};

// ---------------------------------------------------------------------------
// API Helpers & Utilities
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
  }, 3000);
}

function starSvg() {
  return `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
}

function bookmarkSvg(filled) {
  return `<svg width="13" height="13" viewBox="0 0 24 24" fill="${filled ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path></svg>`;
}

// ---------------------------------------------------------------------------
// Reusable Book Components
// ---------------------------------------------------------------------------
function renderStarRater(bookId, currentRating) {
  const rated = Math.round(Number(currentRating || 0));
  let buttons = "";
  for (let s = 1; s <= 5; s++) {
    const filled = s <= rated ? " is-filled" : "";
    buttons += `<button type="button" class="star-btn${filled}" data-rate-book="${bookId}" data-stars="${s}" aria-label="Rate ${s} out of 5 stars" title="Rate ${s} stars">${starSvg()}</button>`;
  }
  return `<div class="star-rater" data-book-stars="${bookId}">${buttons}</div>`;
}

const GENRE_CLOTH_COLORS = {
  "Fantasy": "#233D4D",
  "Science Fiction": "#1B4D3E",
  "Mystery & Thriller": "#3B2838",
  "Romance": "#6B2D3E",
  "Historical Fiction": "#4A3B2C",
  "Classics": "#2D3E33",
  "Philosophy & Religion": "#2E3B4E",
  "Psychology & Self-Help": "#284B47",
  "Science & Tech": "#1F3A52",
  "History": "#51362A",
  "Biography & Memoir": "#3D405B",
  "Horror": "#2B2428",
  "Business & Economics": "#2C423F",
  "Poetry & Arts": "#5A3A47",
  "Young Adult": "#274C5E",
  "Humor & Comics": "#3B4D2B",
};

function buildClothCoverHtml(title, author, genre) {
  const bg = GENRE_CLOTH_COLORS[genre] || "#1B4D3E";
  return `
    <div class="cloth-cover" style="--cloth-bg:${bg}">
      <span class="cloth-genre">${escapeHtml(genre || "Book")}</span>
      <span class="cloth-title">${escapeHtml(title || "Untitled")}</span>
      <span class="cloth-author">${escapeHtml(author || "")}</span>
    </div>
  `;
}

window.handleCoverError = function handleCoverError(imgEl) {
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

function cleanReasonText(raw) {
  return String(raw || "").replaceAll(" • ", ". ");
}

function renderBookItem(book, opts = {}) {
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const year = book.original_publication_year || "";
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);

  const badgeText = opts.badge || "";
  const reasonText = cleanReasonText(opts.reason !== undefined ? opts.reason : (book.reason || ""));

  return `
    <article class="book-item">
      <div class="book-cover-wrap">
        <div class="book-cover-frame">
          ${renderCoverArt(book)}
        </div>
        ${badgeText ? `<span class="book-match-tag">${escapeHtml(badgeText)}</span>` : ""}
      </div>
      <h3 class="book-title" title="${title}">${title}</h3>
      <p class="book-author" title="${author}">${author}${year ? `, ${year}` : ""}</p>
      <div class="book-meta-row">
        <span class="genre-tag">${genre}</span>
        <span class="avg-rating">${avg} avg</span>
      </div>
      ${reasonText ? `<p class="book-reason">${escapeHtml(reasonText)}</p>` : ""}
      <div class="book-actions">
        ${renderStarRater(bid, userRating)}
        <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}">
          ${bookmarkSvg(isSaved)}
          <span>${isSaved ? "Saved" : "Save"}</span>
        </button>
      </div>
    </article>
  `;
}

function renderFeaturedBook(book, algoKey, nRatings) {
  const container = document.getElementById("featured-pick");
  if (!book) {
    container.innerHTML = `<div class="empty-state">No books match this genre filter. Switch back to All genres to view recommendations.</div>`;
    return;
  }
  const bid = book.book_id;
  const title = escapeHtml(book.title);
  const author = escapeHtml(book.authors);
  const year = book.original_publication_year || "";
  const genre = escapeHtml(book.primary_genre || "Fiction");
  const avg = Number(book.average_rating || 4.0).toFixed(2);
  const userRating = state.user?.ratings_map?.[String(bid)] || 0;
  const isSaved = (state.user?.reading_list_ids || []).includes(bid);

  const scoreLabel =
    (algoKey === "tf_ncf" || algoKey === "svd") && nRatings > 0
      ? `Predicted ${Number(book.predicted_rating).toFixed(1)} / 5`
      : `${Math.round(book.match_score)}% match`;

  container.innerHTML = `
    <div class="featured-layout">
      <div class="book-cover-frame">
        ${renderCoverArt(book)}
      </div>
      <div>
        <p class="featured-label">Top pick for you</p>
        <h2 class="featured-title">${title}</h2>
        <p class="featured-author">${author}${year ? `, ${year}` : ""}</p>
        <div class="featured-metrics">
          <span class="genre-tag">${genre}</span>
          <span class="avg-rating">${avg} community avg</span>
          <span class="genre-tag">${escapeHtml(scoreLabel)}</span>
        </div>
        <p class="featured-reason">${escapeHtml(cleanReasonText(book.reason))}</p>
        <div class="book-actions">
          ${renderStarRater(bid, userRating)}
          <button type="button" class="shelf-btn${isSaved ? " is-saved" : ""}" data-toggle-shelf="${bid}">
            ${bookmarkSvg(isSaved)}
            <span>${isSaved ? "Saved" : "Save to shelf"}</span>
          </button>
        </div>
      </div>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Reader Header & Demo Persona Switcher
// ---------------------------------------------------------------------------
function updateHeaderReader() {
  const u = state.user;
  if (!u) return;
  const firstName = u.display_name.split("(")[0].trim();
  document.getElementById("reader-avatar").textContent = firstName.charAt(0).toUpperCase();
  document.getElementById("reader-name").textContent = firstName;
  document.getElementById("reader-badge").textContent =
    u.ratings_count === 0 ? "Cold start (0 ratings)" : `${u.ratings_count} ratings`;

  // Refresh demo list highlight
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

// ---------------------------------------------------------------------------
// View Loaders
// ---------------------------------------------------------------------------
async function loadForYou() {
  if (!state.user) return;
  const params = new URLSearchParams({
    user_id: state.user.user_id,
    algorithm: state.algorithm,
    genre: state.forYouGenre,
    limit: "13",
  });
  const data = await api(`/api/recommendations?${params}`);
  state.user = data.user;
  updateHeaderReader();

  const firstName = state.user.display_name.split("(")[0].trim();
  document.getElementById("foryou-heading").textContent = `Picked for ${firstName}`;
  document.getElementById("foryou-strategy").textContent = data.strategy_note;
  updateStageTrack(state.user.ai_mode.stage);
  document.getElementById("cold-start-callout").hidden = state.user.ratings_count > 0;

  const [topPick, ...rest] = data.books;
  renderFeaturedBook(topPick, state.algorithm, state.user.ratings_count);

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
          : `${Math.round(b.match_score)}% match`;
      return renderBookItem(b, { badge });
    })
    .join("");
}

async function loadBrowse() {
  const params = new URLSearchParams({
    q: state.browseQuery,
    genre: state.browseGenre,
    limit: "20",
  });
  const data = await api(`/api/books/search?${params}`);
  const statusEl = document.getElementById("browse-status");
  if (state.browseQuery.trim()) {
    statusEl.textContent = `Results for "${state.browseQuery.trim()}" (${data.books.length})`;
  } else if (state.browseGenre !== "All Genres") {
    statusEl.textContent = `Top books in ${state.browseGenre}`;
  } else {
    statusEl.textContent = "Most rated books across the catalog";
  }

  const grid = document.getElementById("browse-grid");
  if (!data.books.length) {
    grid.innerHTML = `<div class="empty-state">No books matched your search. Try an author name or broader term.</div>`;
    return;
  }
  grid.innerHTML = data.books
    .map((b) => {
      const r = state.user?.ratings_map?.[String(b.book_id)];
      return renderBookItem(b, { badge: r ? `Rated ${r}/5` : "", reason: "" });
    })
    .join("");
}

async function searchSimilarSeeds(query) {
  const data = await api(`/api/books/search?q=${encodeURIComponent(query)}&limit=20`);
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
  const data = await api(`/api/books/${bookId}/similar?limit=8`);
  const s = data.seed;
  const panel = document.getElementById("seed-book-panel");
  const genresClean = String(s.genres || "").split("|").filter(Boolean).join(", ");
  panel.innerHTML = `
    <div class="seed-layout">
      <div class="book-cover-frame">
        ${renderCoverArt(s)}
      </div>
      <div>
        <p class="featured-label">Selected reference book</p>
        <h2 class="featured-title">${escapeHtml(s.title)}</h2>
        <p class="featured-author">${escapeHtml(s.authors)}, ${s.original_publication_year || ""}</p>
        <div class="featured-metrics">
          <span class="genre-tag">${escapeHtml(genresClean || s.primary_genre)}</span>
          <span class="avg-rating">${Number(s.average_rating).toFixed(2)} community avg</span>
        </div>
        ${s.top_tags ? `<p class="seed-tags"><strong>Themes:</strong> ${escapeHtml(s.top_tags)}</p>` : ""}
      </div>
    </div>
  `;

  const grid = document.getElementById("similar-grid");
  grid.innerHTML = data.books
    .map((b) =>
      renderBookItem(b, {
        badge: `${Math.round(b.similarity_pct)}% similar`,
        reason: `Shares themes and neural readership overlap with ${s.title.slice(0, 34)}`,
      })
    )
    .join("");
}

async function loadExplore() {
  if (!state.user) return;
  const data = await api(`/api/explore?user_id=${state.user.user_id}&limit=8`);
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
    .map((b) =>
      renderBookItem(b, {
        badge: `${Math.round(b.bridge_score)}% bridge`,
        reason: b.reason,
      })
    )
    .join("");
}

async function loadShelf() {
  if (!state.user) return;
  const data = await api(`/api/user/${state.user.user_id}`);
  state.user = data.user;
  updateHeaderReader();

  document.getElementById("shelf-heading").textContent = `${state.user.display_name.split("(")[0].trim()}'s reading profile`;

  // Favorite genres toggles
  state.profileSelectedGenres = new Set(state.user.favorite_genres || []);
  const pillWrap = document.getElementById("profile-genre-pills");
  pillWrap.innerHTML = state.genres
    .map(
      (g) =>
        `<button type="button" class="genre-toggle${state.profileSelectedGenres.has(g) ? " is-selected" : ""}" data-profile-genre="${escapeHtml(g)}">${escapeHtml(g)}</button>`
    )
    .join("");

  // Reading list
  const rlWrap = document.getElementById("reading-list-container");
  if (!data.reading_list.length) {
    rlWrap.innerHTML = `<p class="muted-note">No saved books yet. Click Save on any recommendation to build your reading list.</p>`;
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

  // Genre breakdown horizontal bars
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
            <span style="text-align:right;font-weight:600">${item.count}</span>
          </div>
        `;
      })
      .join("");
  }

  // Ratings history
  document.getElementById("rated-books-count").textContent = `${data.ratings_history.length} total`;
  const histWrap = document.getElementById("ratings-history-list");
  if (!data.ratings_history.length) {
    histWrap.innerHTML = `<p class="muted-note">No books rated yet. Rate a book from For you or Browse catalog to transition out of Cold-Start mode.</p>`;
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
            ${renderStarRater(r.book_id, r.rating)}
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

  // KPIs
  const kpiEl = document.getElementById("eval-kpi-strip");
  kpiEl.innerHTML = `
    <div class="kpi-cell"><span class="kpi-value">${Number(stats.catalog_books_count || 10000).toLocaleString()}</span><span class="kpi-label">Books in catalog</span></div>
    <div class="kpi-cell"><span class="kpi-value">${Number(stats.train_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Training ratings (80%)</span></div>
    <div class="kpi-cell"><span class="kpi-value">${Number(stats.test_ratings_count || 0).toLocaleString()}</span><span class="kpi-label">Held-out test ratings (20%)</span></div>
    <div class="kpi-cell"><span class="kpi-value">${stats.matrix_sparsity_pct || 0}%</span><span class="kpi-label">Interaction matrix sparsity</span></div>
  `;

  const proto = ev.evaluation_protocol || {};
  document.getElementById("eval-protocol-note").textContent =
    `Top-${proto.top_k || 10} evaluated across ${proto.ranking_users_sampled || 400} sampled test readers`;

  // Model comparison table with best cell highlighting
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

  // Research Benchmarks (Top-K Sensitivity + API Latency)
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

  // Figures grid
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
// View Navigation & State Actions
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

  if (viewName === "for-you") await loadForYou();
  else if (viewName === "browse") await loadBrowse();
  else if (viewName === "similar") {
    if (!state.similarMatches.length) {
      await searchSimilarSeeds(document.getElementById("similar-search-input").value || "The Hunger Games");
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

// ---------------------------------------------------------------------------
// Global Delegated Event Handlers
// ---------------------------------------------------------------------------
function bindEvents() {
  // Theme switcher (Light / Dark / High-Contrast WCAG 2.2)
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.themeChoice);
    });
  });

  // Navigation tabs
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.getElementById("brand-home").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("for-you");
  });

  // Algorithm segmented switcher
  document.querySelectorAll("#algo-selector .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.algorithm = btn.dataset.algo;
      document.querySelectorAll("#algo-selector .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      await loadForYou();
    });
  });

  // For-you genre filter
  document.getElementById("foryou-genre-filter").addEventListener("change", async (e) => {
    state.forYouGenre = e.target.value;
    await loadForYou();
  });

  // Browse search (debounced) & genre filter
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

  // Similar books search & dropdown
  let simTimer = null;
  document.getElementById("similar-search-input").addEventListener("input", (e) => {
    clearTimeout(simTimer);
    simTimer = setTimeout(() => searchSimilarSeeds(e.target.value), 260);
  });
  document.getElementById("similar-book-select").addEventListener("change", async (e) => {
    state.selectedSeedBookId = Number(e.target.value);
    await loadSimilarForBook(state.selectedSeedBookId);
  });

  // Reader popover toggle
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

  // Open Register / Login modals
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

  // Register form submit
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

  // Login form submit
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

  // Save genre preferences on My Shelf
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

  // Delegated clicks (star ratings, shelf toggle, demo switcher, genre pills, modals, zoom)
  document.addEventListener("click", async (e) => {
    // Switch demo user
    const demoBtn = e.target.closest("[data-switch-user]");
    if (demoBtn) {
      await selectUser(Number(demoBtn.dataset.switchUser));
      showToast(`Switched to ${state.user.display_name.split("(")[0].trim()}`);
      return;
    }

    // Rate book (1-5 stars)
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
      await switchView(state.activeView);
      return;
    }

    // Toggle reading list shelf
    const shelfBtn = e.target.closest("[data-toggle-shelf]");
    if (shelfBtn && state.user) {
      const bookId = Number(shelfBtn.dataset.toggleShelf);
      const res = await api(`/api/user/${state.user.user_id}/reading-list/${bookId}`, { method: "POST" });
      state.user = res.user;
      showToast(res.message);
      await switchView(state.activeView);
      return;
    }

    // Delete rating on My Shelf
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

    // Profile genre pill toggle
    const profPill = e.target.closest("[data-profile-genre]");
    if (profPill) {
      const g = profPill.dataset.profileGenre;
      if (state.profileSelectedGenres.has(g)) state.profileSelectedGenres.delete(g);
      else state.profileSelectedGenres.add(g);
      profPill.classList.toggle("is-selected");
      return;
    }

    // Register modal genre pill toggle
    const regPill = e.target.closest("[data-reg-genre]");
    if (regPill) {
      const g = regPill.dataset.regGenre;
      if (state.registerSelectedGenres.has(g)) state.registerSelectedGenres.delete(g);
      else state.registerSelectedGenres.add(g);
      regPill.classList.toggle("is-selected");
      return;
    }

    // Lightbox zoom
    const zoomBtn = e.target.closest("[data-zoom-src]");
    if (zoomBtn) {
      document.getElementById("lightbox-img").src = zoomBtn.dataset.zoomSrc;
      document.getElementById("lightbox-caption").textContent = zoomBtn.dataset.zoomCaption;
      document.getElementById("lightbox-modal").hidden = false;
      return;
    }

    // Close modals
    const closeBtn = e.target.closest("[data-close-modal]");
    if (closeBtn) {
      document.getElementById(closeBtn.dataset.closeModal).hidden = true;
      return;
    }
    if (e.target.classList.contains("modal-backdrop")) {
      e.target.hidden = true;
    }
  });

  // Escape closes modals and popover
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closePopover();
      document.querySelectorAll(".modal-backdrop").forEach((m) => (m.hidden = true));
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

  // Populate genre selects
  const genreOptions = `<option value="All Genres">All genres</option>${state.genres
    .map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`)
    .join("")}`;
  document.getElementById("foryou-genre-filter").innerHTML = genreOptions;
  document.getElementById("browse-genre-filter").innerHTML = genreOptions;

  // Restore last user or default to active demo reader (Sarah)
  const savedUid = Number(localStorage.getItem("folio_user_id") || 0);
  const initialUserId = savedUid || (boot.demo_users[0]?.user_id ?? 1);
  try {
    await selectUser(initialUserId);
  } catch {
    if (boot.demo_users.length) {
      await selectUser(boot.demo_users[0].user_id);
    }
  }
}

init().catch((err) => {
  console.error(err);
  showToast("Could not connect to recommendation server.");
});
