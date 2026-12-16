const TAG_ORDER = ["modality", "paper_type", "backbone", "objective", "tokenization", "topology"];
// Payloads written before the Brain-FM expansion carry no modalities; every
// paper accepted then was an EEG-FM, so EEG is the correct default.
const LEGACY_MODALITIES = ["eeg"];

const TAG_LABELS = {
  modality: {
    eeg: "EEG",
    meg: "MEG",
    ieeg: "iEEG / ECoG",
    spikes: "Spikes / Calcium",
    fmri: "fMRI",
    fnirs: "fNIRS",
  },
  paper_type: {
    "new-model": "New Model",
    "eeg-fm": "New Model",
    "post-training": "Post-Training",
    benchmark: "Benchmark",
    survey: "Survey",
  },
  backbone: {
    transformer: "Transformer",
    "mamba-ssm": "Mamba-SSM",
    moe: "MoE",
    diffusion: "Diffusion",
  },
  objective: {
    "masked-reconstruction": "Masked Reconstruction",
    autoregressive: "Autoregressive",
    contrastive: "Contrastive",
    "discrete-code-prediction": "Discrete Code Prediction",
  },
  tokenization: {
    "time-patch": "Time Patch",
    "latent-tokens": "Latent Tokens",
    "discrete-tokens": "Discrete Tokens",
  },
  topology: {
    "fixed-montage": "Fixed Montage",
    "channel-flexible": "Channel Flexible",
    "topology-agnostic": "Topology Agnostic",
  },
};

// First-class modality views (?modality=<code>). Short pill labels live in
// TAG_LABELS.modality; these are the sub-digest names shown in the header.
const MODALITY_PARAM = "modality";
const MODALITY_CODES = Object.keys(TAG_LABELS.modality);
const MODALITY_SITE_NAMES = {
  eeg: "EEG Foundation Model Digest",
  meg: "MEG Foundation Model Digest",
  ieeg: "iEEG Foundation Model Digest",
  spikes: "Spiking & Calcium Foundation Model Digest",
  fmri: "fMRI Foundation Model Digest",
  fnirs: "fNIRS Foundation Model Digest",
};
const MODALITY_TAB_NAMES = {
  eeg: "EEG-FM Digest",
  meg: "MEG-FM Digest",
  ieeg: "iEEG-FM Digest",
  spikes: "Spiking-FM Digest",
  fmri: "fMRI-FM Digest",
  fnirs: "fNIRS-FM Digest",
};
const BRAIN_TAB_NAME = "Brain-FM Digest";

const MONTH_CACHE_SCHEMA_VERSION = "v1";
const MONTH_CACHE_PREFIX = "eegfm:monthPayload";
const monthPayloadMem = new Map();
const monthCacheStats = {
  map_hits: 0,
  local_hits: 0,
  network_hits: 0,
  cache_writes: 0,
  last_run: null,
  active_run: null,
};

function norm(s) {
  return String(s || "").toLowerCase();
}

/** @param {Date} d */
function formatLocalDate(d) {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

/** @param {{ dateFrom: string; dateTo: string }} state @param {"3m"|"year"|"last-year"} preset */
function applyDatePreset(state, preset) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  let from = null;
  let to = null;
  if (preset === "3m") {
    const d = new Date(today);
    d.setMonth(d.getMonth() - 3);
    from = d;
    to = today;
  } else if (preset === "year") {
    from = new Date(today.getFullYear(), 0, 1);
    to = today;
  } else if (preset === "last-year") {
    const y = today.getFullYear() - 1;
    from = new Date(y, 0, 1);
    to = new Date(y, 11, 31);
  }
  state.dateFrom = from ? formatLocalDate(from) : "";
  state.dateTo = to ? formatLocalDate(to) : "";
}

function esc(s) {
  return String(s || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function asArray(value) {
  return Array.isArray(value) ? value : [];
}

function safeNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function csvEscape(value) {
  const text = String(value ?? "");
  if (!text.includes('"') && !text.includes(",") && !text.includes("\n") && !text.includes("\r")) {
    return text;
  }
  return `"${text.replaceAll('"', '""')}"`;
}

function csvLine(values) {
  return values.map((value) => csvEscape(value)).join(",");
}

function monthDisplayLabel(month) {
  if (!month) {
    return "";
  }
  const [year, mon] = String(month).split("-");
  const y = Number(year);
  const m = Number(mon);
  if (!Number.isFinite(y) || !Number.isFinite(m) || m < 1 || m > 12) {
    return String(month);
  }
  return new Date(Date.UTC(y, m - 1, 1)).toLocaleString("en-US", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

function tagValueLabel(category, value) {
  const mapping = TAG_LABELS[category] || {};
  if (mapping[value]) {
    return mapping[value];
  }
  return String(value || "").replaceAll("-", " ").replace(/\b\w/g, (m) => m.toUpperCase());
}

async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`fetch_failed:${path}:${response.status}`);
  }
  return response.json();
}

function resolveMonthJsonPath(path, view) {
  const value = String(path || "");
  if (!value) {
    return value;
  }
  if (
    value.startsWith("http://") ||
    value.startsWith("https://") ||
    value.startsWith("/") ||
    value.startsWith("./") ||
    value.startsWith("../")
  ) {
    return value;
  }
  return view === "explore" ? `../${value}` : value;
}

function resolveSiteJsonPath(path, view) {
  const value = String(path || "").trim();
  if (!value) {
    return value;
  }
  if (
    value.startsWith("http://") ||
    value.startsWith("https://") ||
    value.startsWith("/") ||
    value.startsWith("./") ||
    value.startsWith("../")
  ) {
    return value;
  }
  if (view === "month") {
    return `../../${value}`;
  }
  if (view === "explore" || view === "models" || view === "process") {
    return `../${value}`;
  }
  return value;
}

function mountArchGraphs(root) {
  if (typeof window !== "undefined" && window.ArchGraph && typeof window.ArchGraph.mountAll === "function") {
    window.ArchGraph.mountAll(root);
  }
}

function normalizeMonthRev(monthRev) {
  const value = String(monthRev || "").trim();
  return value || "legacy";
}

function buildMonthCacheKey(month, monthRev) {
  return `${MONTH_CACHE_PREFIX}:${MONTH_CACHE_SCHEMA_VERSION}:${String(month || "").trim()}:${normalizeMonthRev(
    monthRev,
  )}`;
}

function monthStorage(storeName) {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return storeName === "local" ? window.localStorage : window.sessionStorage;
  } catch (_err) {
    return null;
  }
}

function startMonthSearchRun(totalMonths) {
  const summary = {
    map_hits: 0,
    local_hits: 0,
    network_hits: 0,
    months_total: safeNumber(totalMonths, 0),
    months_loaded: 0,
  };
  monthCacheStats.active_run = summary;
  monthCacheStats.last_run = { ...summary };
}

function finalizeMonthSearchRun() {
  if (!monthCacheStats.active_run) {
    return;
  }
  monthCacheStats.last_run = { ...monthCacheStats.active_run };
  monthCacheStats.active_run = null;
}

function incrementMonthMetric(key) {
  if (!Object.prototype.hasOwnProperty.call(monthCacheStats, key)) {
    return;
  }
  monthCacheStats[key] += 1;
  if (monthCacheStats.active_run && Object.prototype.hasOwnProperty.call(monthCacheStats.active_run, key)) {
    monthCacheStats.active_run[key] += 1;
  }
}

function noteMonthLoadedForRun() {
  if (monthCacheStats.active_run) {
    monthCacheStats.active_run.months_loaded += 1;
  }
}

function parseStoredPayload(raw, removeCorrupt) {
  if (raw === null) {
    return null;
  }
  try {
    return JSON.parse(raw);
  } catch (_err) {
    if (typeof removeCorrupt === "function") {
      removeCorrupt();
    }
    return null;
  }
}

function getMonthPayloadFromCache(month, monthRev) {
  const key = buildMonthCacheKey(month, monthRev);
  if (monthPayloadMem.has(key)) {
    incrementMonthMetric("map_hits");
    return monthPayloadMem.get(key);
  }

  const local = monthStorage("local");
  if (local) {
    const payload = parseStoredPayload(
      (() => {
        try {
          return local.getItem(key);
        } catch (_err) {
          return null;
        }
      })(),
      () => {
        try {
          local.removeItem(key);
        } catch (_removeErr) {
          // Ignore storage failures and treat as cache miss.
        }
      },
    );
    if (payload !== null) {
      monthPayloadMem.set(key, payload);
      incrementMonthMetric("local_hits");
      return payload;
    }
  }

  const legacySession = monthStorage("session");
  if (!legacySession) {
    return null;
  }
  const migratedPayload = parseStoredPayload(
    (() => {
      try {
        return legacySession.getItem(key);
      } catch (_err) {
        return null;
      }
    })(),
    () => {
      try {
        legacySession.removeItem(key);
      } catch (_removeErr) {
        // Ignore storage failures and treat as cache miss.
      }
    },
  );
  if (migratedPayload === null) {
    return null;
  }

  monthPayloadMem.set(key, migratedPayload);
  incrementMonthMetric("local_hits");
  if (local) {
    try {
      local.setItem(key, JSON.stringify(migratedPayload));
      legacySession.removeItem(key);
    } catch (_err) {
      // Ignore storage migration failures.
    }
  }
  return migratedPayload;
}

function setMonthPayloadCache(month, monthRev, payload) {
  const key = buildMonthCacheKey(month, monthRev);
  monthPayloadMem.set(key, payload);
  incrementMonthMetric("cache_writes");
  const local = monthStorage("local");
  if (!local) {
    return;
  }
  try {
    local.setItem(key, JSON.stringify(payload));
  } catch (_err) {
    // Ignore storage failures and continue with memory cache only.
  }
}

async function loadMonthPayloadCached({ month, jsonPath, view, monthRev }) {
  const monthKey = String(month || "").trim();
  const resolvedPath = resolveMonthJsonPath(jsonPath, view);
  if (!monthKey || !resolvedPath) {
    return parseMonthPayload({}, monthKey);
  }

  const cached = getMonthPayloadFromCache(monthKey, monthRev);
  if (cached !== null) {
    return parseMonthPayload(cached, monthKey);
  }

  const raw = await fetchJson(resolvedPath);
  incrementMonthMetric("network_hits");
  setMonthPayloadCache(monthKey, monthRev, raw);
  return parseMonthPayload(raw, monthKey);
}

function clearMonthMemCache() {
  monthPayloadMem.clear();
}

function clearMonthStorageByPrefix(storage) {
  if (!storage) {
    return;
  }
  try {
    const toRemove = [];
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i);
      if (key && key.startsWith(MONTH_CACHE_PREFIX)) {
        toRemove.push(key);
      }
    }
    for (const key of toRemove) {
      storage.removeItem(key);
    }
  } catch (_err) {
    // Ignore storage failures in test helper.
  }
}

function clearMonthPersistentCache() {
  clearMonthStorageByPrefix(monthStorage("local"));
  clearMonthStorageByPrefix(monthStorage("session"));
}

function clearMonthSessionCache() {
  clearMonthPersistentCache();
}

function currentMonthCacheEntryCounts() {
  const mapEntries = monthPayloadMem.size;
  let localEntries = 0;
  const local = monthStorage("local");
  if (local) {
    try {
      for (let i = 0; i < local.length; i += 1) {
        const key = local.key(i);
        if (key && key.startsWith(MONTH_CACHE_PREFIX)) {
          localEntries += 1;
        }
      }
    } catch (_err) {
      // Ignore storage read failures and report best-effort counts.
    }
  }
  return {
    map_entries: mapEntries,
    local_entries: localEntries,
  };
}

function resetMonthCacheStats() {
  monthCacheStats.map_hits = 0;
  monthCacheStats.local_hits = 0;
  monthCacheStats.network_hits = 0;
  monthCacheStats.cache_writes = 0;
  monthCacheStats.last_run = null;
  monthCacheStats.active_run = null;
}

function currentMonthCacheStats() {
  const cumulative = {
    map_hits: monthCacheStats.map_hits,
    local_hits: monthCacheStats.local_hits,
    network_hits: monthCacheStats.network_hits,
    cache_writes: monthCacheStats.cache_writes,
  };
  const lastRun = monthCacheStats.active_run
    ? { ...monthCacheStats.active_run }
    : monthCacheStats.last_run
    ? { ...monthCacheStats.last_run }
    : null;
  return {
    cumulative,
    last_run: lastRun,
    map_hits: cumulative.map_hits,
    local_hits: cumulative.local_hits,
    session_hits: cumulative.local_hits,
    network_hits: cumulative.network_hits,
    cache_writes: cumulative.cache_writes,
  };
}

function parseFallbackMonths(raw) {
  try {
    const parsed = JSON.parse(raw || "[]");
    return asArray(parsed).map((m) => String(m)).filter(Boolean);
  } catch (_err) {
    return [];
  }
}

function normalizeStats(raw, papers) {
  const stats = raw && typeof raw === "object" ? raw : {};
  const summarized = papers.filter((paper) => paper.summary).length;
  return {
    candidates: safeNumber(stats.candidates, papers.length),
    accepted: safeNumber(stats.accepted, papers.length),
    summarized: safeNumber(stats.summarized, summarized),
  };
}

function normalizePaper(raw, month) {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const looksLikeLegacySummary = Boolean(raw.tags && raw.key_points && raw.unique_contribution);
  const summary =
    raw.summary && typeof raw.summary === "object"
      ? raw.summary
      : raw.paper_summary && typeof raw.paper_summary === "object"
      ? raw.paper_summary
      : looksLikeLegacySummary
      ? raw
      : null;

  const arxivIdBase = String(raw.arxiv_id_base || summary?.arxiv_id_base || "").trim();
  if (!arxivIdBase) {
    return null;
  }

  const links = raw.links && typeof raw.links === "object" ? raw.links : {};
  const absUrl = String(links.abs || "").trim() || `https://arxiv.org/abs/${arxivIdBase}`;
  const pdfUrl = String(links.pdf || "").trim();

  return {
    month: String(month || "").trim(),
    arxiv_id_base: arxivIdBase,
    arxiv_id: String(raw.arxiv_id || "").trim(),
    title: String(raw.title || summary?.title || "").trim(),
    published_date: String(raw.published_date || summary?.published_date || "").trim(),
    authors: asArray(raw.authors).map((author) => String(author)).filter(Boolean),
    categories: asArray(raw.categories || summary?.categories).map((cat) => String(cat)).filter(Boolean),
    links: { abs: absUrl, pdf: pdfUrl },
    triage:
      raw.triage && typeof raw.triage === "object"
        ? {
            decision: String(raw.triage.decision || "accept"),
            confidence: safeNumber(raw.triage.confidence, 0),
            reasons: asArray(raw.triage.reasons).map((item) => String(item)),
          }
        : { decision: "accept", confidence: 0, reasons: [] },
    modalities: normalizeModalities(raw),
    summary,
    summary_failed_reason: String(raw.summary_failed_reason || "").trim(),
    architecture: normalizeArchitecture(raw.architecture),
  };
}

function normalizeModalities(raw) {
  const source = Array.isArray(raw.modalities)
    ? raw.modalities
    : raw.triage && Array.isArray(raw.triage.modalities)
    ? raw.triage.modalities
    : LEGACY_MODALITIES;
  const known = TAG_LABELS.modality;
  const out = [];
  for (const value of source) {
    const code = String(value || "").trim().toLowerCase();
    if (code && known[code] && !out.includes(code)) {
      out.push(code);
    }
  }
  return out;
}

function normalizeModalityCode(value) {
  const code = String(value || "").trim().toLowerCase();
  return MODALITY_CODES.includes(code) ? code : "";
}

function readModalityFromUrl() {
  if (typeof window === "undefined") {
    return "";
  }
  try {
    return normalizeModalityCode(new URLSearchParams(window.location.search).get(MODALITY_PARAM));
  } catch (_err) {
    return "";
  }
}

function writeModalityToUrl(modality) {
  if (typeof window === "undefined" || !window.history || !window.history.replaceState) {
    return;
  }
  window.history.replaceState(window.history.state, "", withModality(window.location.href, modality));
}

// Adds/replaces/removes ?modality= on an internal href, keeping other query
// params and the #fragment. External, mailto, and pure-fragment links pass through.
function withModality(href, modality) {
  const raw = String(href || "");
  if (!raw || /^(mailto:|#)/i.test(raw)) {
    return raw;
  }
  if (/^https?:/i.test(raw) && typeof window !== "undefined" && !raw.startsWith(window.location.origin)) {
    return raw;
  }
  const hashIndex = raw.indexOf("#");
  const hash = hashIndex >= 0 ? raw.slice(hashIndex) : "";
  const beforeHash = hashIndex >= 0 ? raw.slice(0, hashIndex) : raw;
  const queryIndex = beforeHash.indexOf("?");
  const path = queryIndex >= 0 ? beforeHash.slice(0, queryIndex) : beforeHash;
  const params = new URLSearchParams(queryIndex >= 0 ? beforeHash.slice(queryIndex + 1) : "");
  if (modality) {
    params.set(MODALITY_PARAM, modality);
  } else {
    params.delete(MODALITY_PARAM);
  }
  const query = params.toString();
  return `${path}${query ? `?${query}` : ""}${hash}`;
}

function paperHasModality(paper, modality) {
  return !modality || asArray(paper?.modalities).includes(modality);
}

function modalityLabel(modality) {
  return modality ? tagValueLabel("modality", modality) : "";
}

// Per-modality accepted counts for a manifest row. Older manifests have no
// modality_counts; everything in them was accepted as EEG.
function rowModalityCount(row, modality) {
  const accepted = safeNumber(row?.stats?.accepted, 0);
  if (!modality) {
    return accepted;
  }
  const counts = row?.modality_counts;
  if (counts && typeof counts === "object") {
    return safeNumber(counts[modality], 0);
  }
  return modality === "eeg" ? accepted : 0;
}

function manifestModalityTotals(monthRows) {
  const totals = { "": 0 };
  for (const code of MODALITY_CODES) {
    totals[code] = 0;
  }
  for (const row of Array.isArray(monthRows) ? monthRows : []) {
    for (const code of Object.keys(totals)) {
      totals[code] += rowModalityCount(row, code);
    }
  }
  return totals;
}

function paperModalityTotals(papers) {
  const totals = { "": papers.length };
  for (const code of MODALITY_CODES) {
    totals[code] = papers.filter((paper) => paperHasModality(paper, code)).length;
  }
  return totals;
}

// Header chrome for the active modality: pill state and counts, sub-digest
// title, tab title, and modality-carrying internal nav links.
function syncModalityChrome(modality, totals) {
  if (typeof document === "undefined") {
    return;
  }
  document.querySelectorAll(".modality-nav .modality-pill").forEach((pill) => {
    const code = normalizeModalityCode(pill.getAttribute("data-modality"));
    const active = code === modality;
    pill.classList.toggle("active", active);
    if (active) {
      pill.setAttribute("aria-current", "page");
    } else {
      pill.removeAttribute("aria-current");
    }
    const countEl = pill.querySelector(".modality-pill-count");
    if (countEl) {
      const value = totals && Object.prototype.hasOwnProperty.call(totals, code) ? totals[code] : null;
      countEl.textContent = value === null ? "" : String(value);
    }
  });
  document.querySelectorAll(".site-nav a.site-nav-link:not(.site-nav-link-repo), a.site-title-link").forEach((link) => {
    if (!link.dataset.baseHref) {
      link.dataset.baseHref = link.getAttribute("href") || "";
    }
    link.setAttribute("href", withModality(link.dataset.baseHref, modality));
  });
  const titleLink = document.querySelector(".site-title-link");
  if (titleLink) {
    if (!titleLink.dataset.baseTitle) {
      titleLink.dataset.baseTitle = titleLink.textContent || "";
    }
    titleLink.textContent = modality ? MODALITY_SITE_NAMES[modality] : titleLink.dataset.baseTitle;
  }
  const root = document.documentElement;
  if (!root.dataset.baseTitle) {
    root.dataset.baseTitle = document.title;
  }
  document.title = modality
    ? root.dataset.baseTitle.replace(BRAIN_TAB_NAME, MODALITY_TAB_NAMES[modality])
    : root.dataset.baseTitle;
  if (document.body) {
    document.body.dataset.modality = modality || "all";
  }
}

// Pills switch the view in place on pages that host the digest app; other
// pages (About, Model Gallery) keep the plain links to the home view.
function bindModalityNav(onChange) {
  const nav = typeof document !== "undefined" ? document.querySelector(".modality-nav") : null;
  if (!nav || nav.dataset.bound === "1") {
    return;
  }
  nav.dataset.bound = "1";
  nav.addEventListener("click", (event) => {
    const pill = event.target && typeof event.target.closest === "function" ? event.target.closest(".modality-pill") : null;
    if (!pill || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
      return;
    }
    event.preventDefault();
    const modality = normalizeModalityCode(pill.getAttribute("data-modality"));
    writeModalityToUrl(modality);
    onChange(modality);
  });
}

// Summary tags plus the triage-derived modality, so modality filters, chips,
// and CSV export reuse the tag machinery.
function paperTags(paper) {
  const tags = paper?.summary?.tags;
  const base = tags && typeof tags === "object" ? tags : {};
  return { ...base, modality: asArray(paper?.modalities) };
}

function normalizeArchitecture(raw) {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const factSheet = raw.fact_sheet && typeof raw.fact_sheet === "object" ? raw.fact_sheet : null;
  return {
    status: String(raw.status || "").trim(),
    hf_repo: String(raw.hf_repo || "").trim(),
    graph_path: String(raw.graph_path || "").trim(),
    skip_reason: String(raw.skip_reason || "").trim(),
    fact_sheet: factSheet,
  };
}

function parseMonthPayload(payload, fallbackMonth) {
  if (Array.isArray(payload)) {
    const papers = payload
      .map((row) => normalizePaper(row, fallbackMonth))
      .filter((row) => row !== null);
    return {
      month: String(fallbackMonth || ""),
      stats: normalizeStats({}, papers),
      papers,
      top_picks: [],
      featured_paper_id: undefined,
      has_featured_paper_id: false,
    };
  }
  if (!payload || typeof payload !== "object") {
    return {
      month: String(fallbackMonth || ""),
      stats: normalizeStats({}, []),
      papers: [],
      top_picks: [],
      featured_paper_id: undefined,
      has_featured_paper_id: false,
    };
  }
  const month = String(payload.month || fallbackMonth || "");
  const rows = asArray(payload.papers);
  const papers = rows.map((row) => normalizePaper(row, month)).filter((row) => row !== null);
  const topPicks = asArray(payload.top_picks)
    .map((item) => String(item || "").trim())
    .filter(Boolean);
  const hasFeaturedPaperId =
    Object.prototype.hasOwnProperty.call(payload, "featured_paper_id") ||
    Object.prototype.hasOwnProperty.call(payload, "featured_paper");
  const rawFeaturedPaperId = Object.prototype.hasOwnProperty.call(payload, "featured_paper_id")
    ? payload.featured_paper_id
    : payload.featured_paper;
  const featuredPaperId = hasFeaturedPaperId
    ? rawFeaturedPaperId === null
      ? null
      : String(rawFeaturedPaperId || "").trim()
    : undefined;
  return {
    month,
    stats: normalizeStats(payload.stats, papers),
    papers,
    top_picks: topPicks,
    featured_paper_id: featuredPaperId,
    has_featured_paper_id: hasFeaturedPaperId,
  };
}

function normalizeManifest(raw, fallbackMonths) {
  const fallback = {
    latest: fallbackMonths.length ? fallbackMonths[0] : null,
    months: fallbackMonths.map((month) => ({
      month,
      month_label: monthDisplayLabel(month),
      href: `digest/${month}/index.html`,
      json_path: `digest/${month}/papers.json`,
      month_rev: "legacy",
      stats: { candidates: 0, accepted: 0, summarized: 0 },
      empty_state: "unknown",
      featured: null,
    })),
  };
  if (!raw || typeof raw !== "object" || !Array.isArray(raw.months)) {
    return fallback;
  }
  const monthRows = raw.months
    .map((row) => {
      if (!row || typeof row !== "object") {
        return null;
      }
      const month = String(row.month || "").trim();
      if (!month) {
        return null;
      }
      return {
        month,
        month_label: String(row.month_label || monthDisplayLabel(month)),
        href: String(row.href || `digest/${month}/index.html`),
        json_path: String(row.json_path || `digest/${month}/papers.json`),
        month_rev: normalizeMonthRev(row.month_rev),
        stats: normalizeStats(row.stats, []),
        modality_counts:
          row.modality_counts && typeof row.modality_counts === "object"
            ? Object.fromEntries(MODALITY_CODES.map((code) => [code, safeNumber(row.modality_counts[code], 0)]))
            : null,
        empty_state: String(row.empty_state || "unknown"),
        featured:
          row.featured && typeof row.featured === "object"
            ? {
                arxiv_id_base: String(row.featured.arxiv_id_base || "").trim(),
                title: String(row.featured.title || "").trim(),
                one_liner: String(row.featured.one_liner || "").trim(),
                abs_url: String(row.featured.abs_url || "").trim(),
                modalities: asArray(row.featured.modalities)
                  .map((value) => normalizeModalityCode(value))
                  .filter(Boolean),
              }
            : null,
      };
    })
    .filter((row) => row !== null);
  monthRows.sort((a, b) => b.month.localeCompare(a.month));
  return {
    latest: raw.latest ? String(raw.latest) : monthRows[0]?.month || null,
    months: monthRows,
  };
}

function monthHasPapers(monthRow) {
  return safeNumber(monthRow?.stats?.accepted, 0) > 0;
}

function visibleMonthRows(state) {
  return state.monthRows.filter((row) => monthHasPapers(row));
}

function collectTagOptions(papers) {
  const byCategory = {};
  for (const category of TAG_ORDER) {
    byCategory[category] = new Set();
  }
  for (const paper of papers) {
    const tags = paperTags(paper);
    for (const category of TAG_ORDER) {
      for (const value of asArray(tags[category])) {
        const normalized = String(value || "").trim();
        if (normalized) {
          byCategory[category].add(normalized);
        }
      }
    }
  }
  const options = {};
  for (const category of TAG_ORDER) {
    options[category] = [...byCategory[category]].sort((a, b) =>
      tagValueLabel(category, a).localeCompare(tagValueLabel(category, b)),
    );
  }
  return options;
}

function collectExploreTagOptions(state) {
  if (state.papers.length > 0) {
    return collectTagOptions(state.papers);
  }
  const options = {};
  for (const category of TAG_ORDER) {
    options[category] = Object.keys(TAG_LABELS[category] || {}).sort((a, b) =>
      tagValueLabel(category, a).localeCompare(tagValueLabel(category, b)),
    );
  }
  return options;
}

function hasTagFilters(state) {
  return TAG_ORDER.some((category) => state.selectedTags[category].size > 0);
}

function matchesTagFilters(paper, state) {
  const tags = paperTags(paper);
  for (const category of TAG_ORDER) {
    const selected = state.selectedTags[category];
    if (!selected || selected.size === 0) {
      continue;
    }
    const values = tags && typeof tags === "object" ? asArray(tags[category]) : [];
    let matched = false;
    for (const value of values) {
      if (selected.has(String(value))) {
        matched = true;
        break;
      }
    }
    if (!matched) {
      return false;
    }
  }
  return true;
}

function paperHaystack(paper) {
  const summary = paper.summary || {};
  return norm(
    [
      paper.title,
      paper.arxiv_id_base,
      paper.month,
      paper.published_date,
      ...paper.authors,
      summary.one_liner,
      summary.unique_contribution,
      summary.detailed_summary,
      ...asArray(summary.key_points),
    ].join(" "),
  );
}

function sortPapers(papers, sortBy) {
  const copy = [...papers];
  copy.sort((a, b) => {
    if (sortBy === "published_asc") {
      return (
        a.published_date.localeCompare(b.published_date) ||
        a.month.localeCompare(b.month) ||
        a.arxiv_id_base.localeCompare(b.arxiv_id_base)
      );
    }
    if (sortBy === "title_asc") {
      return a.title.localeCompare(b.title) || a.arxiv_id_base.localeCompare(b.arxiv_id_base);
    }
    if (sortBy === "confidence_desc") {
      return (
        safeNumber(b.triage?.confidence, 0) - safeNumber(a.triage?.confidence, 0) ||
        b.published_date.localeCompare(a.published_date) ||
        a.arxiv_id_base.localeCompare(b.arxiv_id_base)
      );
    }
    return (
      b.published_date.localeCompare(a.published_date) ||
      b.month.localeCompare(a.month) ||
      a.arxiv_id_base.localeCompare(b.arxiv_id_base)
    );
  });
  return copy;
}

function monthBaseCount(state) {
  const papers = state.papers.filter((paper) => paperHasModality(paper, state.modality));
  if (state.view === "month" || state.selectedMonth === "all") {
    return papers.length;
  }
  return papers.filter((paper) => paper.month === state.selectedMonth).length;
}

function filteredPapersForState(state) {
  let filtered = state.papers.filter((paper) => paperHasModality(paper, state.modality));
  if (state.view === "explore" && state.selectedMonth !== "all") {
    filtered = filtered.filter((paper) => paper.month === state.selectedMonth);
  }
  if (state.query) {
    filtered = filtered.filter((paper) => paperHaystack(paper).includes(state.query));
  }
  const dateFrom = String(state.dateFrom || "").trim();
  const dateTo = String(state.dateTo || "").trim();
  if (dateFrom) {
    filtered = filtered.filter((paper) => paper.published_date && paper.published_date >= dateFrom);
  }
  if (dateTo) {
    filtered = filtered.filter((paper) => paper.published_date && paper.published_date <= dateTo);
  }
  filtered = filtered.filter((paper) => matchesTagFilters(paper, state));
  filtered = sortPapers(filtered, state.sortBy);

  const featuredPaperId = state.view === "month" ? String(state.featuredPaperId || "") : "";
  if (featuredPaperId) {
    const featuredIndex = filtered.findIndex((paper) => paper.arxiv_id_base === featuredPaperId);
    if (featuredIndex > 0) {
      const [featuredPaper] = filtered.splice(featuredIndex, 1);
      filtered.unshift(featuredPaper);
    }
  }
  return filtered;
}

function monthEmptyMessage(month, stats) {
  const candidates = safeNumber(stats?.candidates, 0);
  const accepted = safeNumber(stats?.accepted, 0);
  const summarized = safeNumber(stats?.summarized, 0);
  if (candidates === 0) {
    return `No arXiv candidates were found for ${monthDisplayLabel(month)}.`;
  }
  if (accepted === 0) {
    return `No papers were accepted by triage for ${monthDisplayLabel(month)}.`;
  }
  if (summarized === 0) {
    return `Accepted papers exist for ${monthDisplayLabel(month)}, but summaries are unavailable.`;
  }
  return `No papers match the current filters for ${monthDisplayLabel(month)}.`;
}

function renderFeaturedNullState(app, state) {
  const slot = app.querySelector("#featured-paper");
  if (!slot) {
    return;
  }
  if (state.view !== "month" || !state.hasFeaturedPaperId) {
    slot.innerHTML = "";
    return;
  }
  if (state.featuredPaperId) {
    const featured = state.papers.find((paper) => paper.arxiv_id_base === state.featuredPaperId);
    if (!featured || paperHasModality(featured, state.modality)) {
      slot.innerHTML = "";
      return;
    }
  }
  const text = state.modality && state.featuredPaperId
    ? `This month's featured paper isn't tagged ${modalityLabel(state.modality)}.`
    : "No featured paper this month. Check back soon!";
  slot.innerHTML = `
    <article class="card featured-empty-card" data-testid="featured-empty-card">
      <p class="featured-empty-card-text">${esc(text)}</p>
    </article>
  `;
}

function renderTagChips(paper) {
  const tags = paperTags(paper);
  const chips = [];
  for (const category of TAG_ORDER) {
    for (const rawValue of asArray(tags[category])) {
      const value = String(rawValue || "").trim();
      if (!value) {
        continue;
      }
      chips.push(
        `<span class="chip chip-${esc(category)}" title="${esc(category.replaceAll("_", " "))}">${esc(
          tagValueLabel(category, value),
        )}</span>`,
      );
    }
  }
  if (!chips.length) {
    return "";
  }
  return `<p class="chips">${chips.join(" ")}</p>`;
}

function renderPaperCard(paper, view, isFeatured) {
  const summary = paper.summary;
  const title = esc(paper.title || paper.arxiv_id_base);
  const absUrl = esc(paper.links?.abs || "#");
  const featured = Boolean(isFeatured) && view === "month";
  const cardClass = `paper-card${featured ? " featured-card" : ""}`;
  const featuredBadge = featured ? '<p class="featured-card-badge">Featured paper</p>' : "";
  const metaParts = [];
  if (view === "explore") {
    metaParts.push(esc(monthDisplayLabel(paper.month)));
  }
  if (paper.published_date) {
    metaParts.push(esc(paper.published_date));
  }
  if (paper.authors.length) {
    metaParts.push(esc(paper.authors.join(", ")));
  }
  const metaHtml = metaParts.length ? `<div class="meta">${metaParts.join(" · ")}</div>` : "";

  if (!summary) {
    const reason = paper.summary_failed_reason || "summary_unavailable";
    return `
      <article class="${cardClass}" id="${esc(paper.arxiv_id_base)}">
        ${featuredBadge}
        <h3><a href="${absUrl}">${title}</a></h3>
        ${metaHtml}
        ${renderTagChips(paper)}
        <p class="summary-failed"><strong>Summary unavailable.</strong> ${esc(reason)}</p>
      </article>
    `;
  }

  const points = asArray(summary.key_points)
    .map((point) => String(point || "").trim())
    .filter(Boolean)
    .slice(0, 3);
  const pointsHtml = points.length
    ? `<ul class="summary-points">${points.map((point) => `<li>${esc(point)}</li>`).join("")}</ul>`
    : "";
  const uniqueContribution = String(summary.unique_contribution || "").trim();
  const uniqueHtml = uniqueContribution
    ? `<p><strong>Unique contribution:</strong> ${esc(uniqueContribution)}</p>`
    : "";
  const detailed = String(summary.detailed_summary || summary.one_liner || "").trim();
  const detailHtml = detailed
    ? `<details class="summary-detail"><summary>Detailed summary</summary><p>${esc(detailed)}</p></details>`
    : "";
  const tagsHtml = renderTagChips(paper);

  const openSource = summary.open_source && typeof summary.open_source === "object" ? summary.open_source : {};
  const codeUrl = String(openSource.code_url || "").trim();
  const weightsUrl = String(openSource.weights_url || "").trim();
  const links = [];
  if (codeUrl) {
    links.push(`<a class="resource-btn resource-btn-code" href="${esc(codeUrl)}">Code Here</a>`);
  }
  if (weightsUrl) {
    links.push(`<a class="resource-btn resource-btn-weights" href="${esc(weightsUrl)}">Model Weights</a>`);
  }
  const architecture = paper.architecture;
  const linksHtml = links.length ? `<div class="resource-links">${links.join("")}</div>` : "";
  const factSheetHtml = renderArchitectureFactSheet(architecture);
  const graphHtml = renderArchitectureGraphHost(architecture, view);

  return `
    <article class="${cardClass}" id="${esc(paper.arxiv_id_base)}">
      ${featuredBadge}
      <h3><a href="${absUrl}">${title}</a></h3>
      ${metaHtml}
      <p><strong>Summary Highlights:</strong></p>
      ${pointsHtml}
      ${uniqueHtml}
      ${detailHtml}
      ${tagsHtml}
      ${factSheetHtml}
      ${graphHtml}
      ${linksHtml}
    </article>
  `;
}

function formatFactValue(key, value) {
  if (key === "num_params") {
    const n = Number(value);
    if (Number.isFinite(n)) {
      return n.toLocaleString("en-US");
    }
  }
  return String(value);
}

function renderArchitectureFactSheet(architecture) {
  if (!architecture || architecture.status !== "ok" || !architecture.fact_sheet) {
    return "";
  }
  const sheet = architecture.fact_sheet;
  const fields = [
    ["model_type", "Model"],
    ["architectures", "Architecture"],
    ["hidden_size", "Hidden size"],
    ["num_layers", "Layers"],
    ["num_attention_heads", "Heads"],
    ["num_key_value_heads", "KV heads"],
    ["context_length", "Context"],
    ["vocab_size", "Vocab"],
    ["num_params", "Params"],
  ];
  const rows = [];
  for (const [key, label] of fields) {
    const value = sheet[key];
    if (value === null || value === undefined || String(value).trim() === "") {
      continue;
    }
    rows.push(`<div><dt>${esc(label)}</dt><dd>${esc(formatFactValue(key, value))}</dd></div>`);
  }
  if (!rows.length) {
    return "";
  }
  return `<div class="arch-fact-sheet"><h4>Architecture</h4><dl>${rows.join("")}</dl></div>`;
}

function renderArchitectureGraphHost(architecture, view) {
  if (!architecture) {
    return "";
  }
  const graphPath = String(architecture.graph_path || "").trim();
  if (!graphPath) {
    return "";
  }
  const src = resolveSiteJsonPath(graphPath, view);
  const archId = String(architecture.hf_repo || "").trim();
  return `<div class="arch-graph-host" data-arch-src="${esc(src)}" data-arch-id="${esc(archId)}"></div>`;
}

function monthHrefForView(month, view) {
  const value = String(month || "").trim();
  if (!value) {
    return "";
  }
  if (view === "models" || view === "explore" || view === "process") {
    return `../digest/${esc(value)}/index.html`;
  }
  if (view === "month") {
    return `../${esc(value)}/index.html`;
  }
  return `digest/${esc(value)}/index.html`;
}

function renderModelArchCard(entry) {
  const title = String(entry.title || entry.label || entry.arxiv_id_base || "Model").trim();
  const label = String(entry.label || "").trim();
  const month = String(entry.month || "").trim();
  const repo = String(entry.hf_repo || "").trim();
  const arxivId = String(entry.arxiv_id_base || "").trim();
  const graphPath = String(entry.graph_path || "").trim();
  const monthHref = month ? `${monthHrefForView(month, "models")}#${esc(arxivId)}` : "";
  const meta = [monthDisplayLabel(month), repo].filter(Boolean).join(" · ");
  const family = String(entry.family || "").trim();
  const graphHtml = graphPath
    ? `<div class="arch-graph-host" data-arch-src="${esc(resolveSiteJsonPath(graphPath, "models"))}" data-arch-id="${esc(repo)}"></div>`
    : "";
  return `
    <article class="model-arch-card paper-card" id="arch-${esc(arxivId)}">
      <p class="hero-kicker">${esc(label || "Architecture")}</p>
      <h2>${esc(title)}</h2>
      ${family ? `<p class="arch-family">${esc(family)}</p>` : ""}
      <p class="small">${esc(meta)}</p>
      ${monthHref ? `<p class="small"><a href="${monthHref}">View in ${esc(monthDisplayLabel(month))} digest</a></p>` : ""}
      ${graphHtml}
    </article>
  `;
}

async function renderModelsGallery(app) {
  const results = app.querySelector("#results");
  if (!results) {
    return;
  }
  const catalogPath = String(app.dataset.archCatalog || "../data/architectures.json");
  let models = [];
  try {
    const catalog = await fetchJson(catalogPath);
    if (Array.isArray(catalog)) {
      models = catalog;
    } else if (catalog && typeof catalog === "object") {
      models = asArray(catalog.models);
    }
  } catch (_err) {
    models = [];
  }
  if (!models.length) {
    results.innerHTML = "<p class='empty-state'>No architecture diagrams yet.</p>";
    return;
  }
  results.innerHTML = models.map((entry) => renderModelArchCard(entry || {})).join("\n");
  mountArchGraphs(results);
}

function buildResultsCsv(papers) {
  const header = [
    "month",
    "published_date",
    "arxiv_id_base",
    "title",
    "authors",
    "categories",
    "triage_decision",
    "triage_confidence",
    "one_liner",
    "unique_contribution",
    "key_points",
    "abs_url",
    "pdf_url",
    "modality",
    "paper_type",
    "backbone",
    "objective",
    "tokenization",
    "topology",
  ];
  const rows = [csvLine(header)];
  for (const paper of papers) {
    const summary = paper.summary || {};
    const tags = paperTags(paper);
    rows.push(
      csvLine([
        paper.month,
        paper.published_date,
        paper.arxiv_id_base,
        paper.title,
        paper.authors.join("; "),
        paper.categories.join("; "),
        paper.triage?.decision || "",
        paper.triage?.confidence ?? "",
        summary.one_liner || "",
        summary.unique_contribution || "",
        asArray(summary.key_points).join(" | "),
        paper.links?.abs || "",
        paper.links?.pdf || "",
        asArray(tags.modality).join("; "),
        asArray(tags.paper_type).join("; "),
        asArray(tags.backbone).join("; "),
        asArray(tags.objective).join("; "),
        asArray(tags.tokenization).join("; "),
        asArray(tags.topology).join("; "),
      ]),
    );
  }
  return `${rows.join("\n")}\n`;
}

function currentResultsFilename(state) {
  const scope = state.selectedMonth === "all" ? "all-months" : state.selectedMonth || "results";
  return `eegfm-digest-search-${scope}.csv`;
}

function downloadCurrentResultsCsv(state) {
  const papers = Array.isArray(state.lastFilteredPapers) ? state.lastFilteredPapers : [];
  if (!papers.length || typeof document === "undefined") {
    return;
  }
  const blob = new Blob([buildResultsCsv(papers)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = currentResultsFilename(state);
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function syncExploreExportState(app, state) {
  if (state.view !== "explore") {
    return;
  }
  const exportBtn = app.querySelector("#export-results-btn");
  if (exportBtn) {
    const ready =
      state.searchTriggered &&
      !(state.loading && state.loading.active) &&
      Array.isArray(state.lastFilteredPapers) &&
      state.lastFilteredPapers.length > 0;
    exportBtn.disabled = !ready;
  }
}

// Tag categories offered as checkbox filters (modality has its own switcher).
const FILTER_TAG_CATEGORIES = TAG_ORDER.filter((category) => category !== "modality");

function renderTagGroups(state, tagOptions, compact, categories = FILTER_TAG_CATEGORIES) {
  const groups = categories.map((category) => {
    const mergedValues = new Set(tagOptions[category] || []);
    for (const value of state.selectedTags[category] || []) {
      mergedValues.add(value);
    }
    const values = [...mergedValues].sort((a, b) =>
      tagValueLabel(category, a).localeCompare(tagValueLabel(category, b)),
    );
    if (!values.length) {
      return "";
    }
    const options = values
      .map((value) => {
        const checked = state.selectedTags[category].has(value) ? " checked" : "";
        return `
          <label class="tag-option">
            <input type="checkbox" data-tag-category="${esc(category)}" data-tag-value="${esc(value)}"${checked}>
            <span>${esc(tagValueLabel(category, value))}</span>
          </label>
        `;
      })
      .join("");
    return `
      <fieldset class="tag-filter tag-filter-${esc(category)}">
        <legend>${esc(category.replaceAll("_", " "))}</legend>
        <div class="tag-options">${options}</div>
      </fieldset>
    `;
  })
    .filter(Boolean)
    .join("");
  if (!groups) {
    return "";
  }
  const cls = compact ? "tag-filter-grid compact" : "tag-filter-grid";
  return `<div class="${cls}">${groups}</div>`;
}

function bindTagCheckboxes(controls, state, app, options = {}) {
  const submitOnly = Boolean(options.submitOnly);
  controls.addEventListener("change", (event) => {
    const target = event.target;
    if (!target || target.tagName !== "INPUT") {
      return;
    }
    const category = target.getAttribute("data-tag-category");
    const value = target.getAttribute("data-tag-value");
    if (!category || !value) {
      return;
    }
    const selected = state.selectedTags[category];
    if (!selected) {
      return;
    }
    if (target.checked) {
      selected.add(value);
    } else {
      selected.delete(value);
    }
    if (submitOnly) {
      return;
    }
    if (options.autoLoad && state.papers.length === 0 && !state.searchTriggered) {
      void runExploreSearch(app, state, { commitQuery: false });
    } else {
      renderResults(app, state);
    }
  });
}

function renderExploreControls(app, state) {
  const controls = app.querySelector("#controls");
  if (!controls) {
    return;
  }
  const tagOptions = collectExploreTagOptions(state);
  const tagGroups = renderTagGroups(state, tagOptions, false);

  controls.innerHTML = `
    <div class="control-row search-only-row">
      <label class="control control-grow" for="search-input">
        <span>Search</span>
        <input id="search-input" data-testid="search-input" type="text" value="${esc(
          state.queryRaw,
        )}" placeholder="title, author, summary">
      </label>
      <button id="search-run-btn" data-testid="search-run-btn" type="button">Search</button>
      <button id="export-results-btn" data-testid="export-results-btn" type="button" disabled>Export CSV</button>
      <button id="reset-filters" type="button">Clear search</button>
    </div>
    <div class="control-row date-filter-row">
      <label class="control" for="date-from">
        <span>Published from</span>
        <input id="date-from" data-testid="date-from" type="date" value="${esc(String(state.dateFrom || "").trim())}">
      </label>
      <label class="control" for="date-to">
        <span>Published to</span>
        <input id="date-to" data-testid="date-to" type="date" value="${esc(String(state.dateTo || "").trim())}">
      </label>
      <div class="date-preset-group">
        <span class="date-preset-label">Presets</span>
        <div class="date-preset-buttons">
          <button type="button" data-testid="date-preset-3m" data-date-preset="3m">Last 3 months</button>
          <button type="button" data-testid="date-preset-year" data-date-preset="year">This year</button>
          <button type="button" data-testid="date-preset-last-year" data-date-preset="last-year">Last year</button>
        </div>
      </div>
      <button id="clear-dates-btn" data-testid="clear-dates-btn" type="button">Clear dates</button>
    </div>
    <p class="small filter-help">Tag filters: OR within each category, AND across categories.</p>
    ${tagGroups}
  `;

  const searchInput = controls.querySelector("#search-input");
  if (searchInput) {
    searchInput.addEventListener("input", (event) => {
      state.queryRaw = event.target.value || "";
    });
  }
  const runBtn = controls.querySelector("#search-run-btn");
  if (runBtn) {
    runBtn.addEventListener("click", () => {
      void runExploreSearch(app, state);
    });
  }
  const exportBtn = controls.querySelector("#export-results-btn");
  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      downloadCurrentResultsCsv(state);
    });
  }
  const resetBtn = controls.querySelector("#reset-filters");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      state.queryRaw = "";
      state.query = "";
      state.dateFrom = "";
      state.dateTo = "";
      for (const category of TAG_ORDER) {
        state.selectedTags[category].clear();
      }
      renderExploreControls(app, state);
      renderResults(app, state);
    });
  }
  const dateFromInput = controls.querySelector("#date-from");
  if (dateFromInput) {
    dateFromInput.addEventListener("change", (event) => {
      const target = event.target;
      if (!target || target.id !== "date-from") {
        return;
      }
      state.dateFrom = String(target.value || "").trim();
      if (state.papers.length === 0 && !state.searchTriggered) {
        void runExploreSearch(app, state, { commitQuery: false });
      } else {
        renderResults(app, state);
      }
    });
  }
  const dateToInput = controls.querySelector("#date-to");
  if (dateToInput) {
    dateToInput.addEventListener("change", (event) => {
      const target = event.target;
      if (!target || target.id !== "date-to") {
        return;
      }
      state.dateTo = String(target.value || "").trim();
      if (state.papers.length === 0 && !state.searchTriggered) {
        void runExploreSearch(app, state, { commitQuery: false });
      } else {
        renderResults(app, state);
      }
    });
  }
  const clearDatesBtn = controls.querySelector("#clear-dates-btn");
  if (clearDatesBtn) {
    clearDatesBtn.addEventListener("click", () => {
      state.dateFrom = "";
      state.dateTo = "";
      renderExploreControls(app, state);
      renderResults(app, state);
    });
  }
  controls.querySelectorAll("[data-date-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.getAttribute("data-date-preset");
      if (!preset) {
        return;
      }
      applyDatePreset(state, preset);
      renderExploreControls(app, state);
      if (state.papers.length === 0 && !state.searchTriggered) {
        void runExploreSearch(app, state, { commitQuery: false });
      } else {
        renderResults(app, state);
      }
    });
  });
  bindTagCheckboxes(controls, state, app, { autoLoad: true });
  syncExploreExportState(app, state);
}

function renderMonthControls(app, state) {
  const controls = app.querySelector("#controls");
  if (!controls) {
    return;
  }
  // Modality is chosen with the header pills, not a tag checkbox.
  const tagOptions = collectTagOptions(state.papers.filter((paper) => paperHasModality(paper, state.modality)));
  const tagGroups = renderTagGroups(state, tagOptions, true, FILTER_TAG_CATEGORIES);
  controls.innerHTML = `
    <div class="control-row month-controls-row">
      <label class="control" for="sort-select">
        <span>Sort</span>
        <select id="sort-select">
          <option value="published_desc"${state.sortBy === "published_desc" ? " selected" : ""}>Newest first</option>
          <option value="published_asc"${state.sortBy === "published_asc" ? " selected" : ""}>Oldest first</option>
          <option value="confidence_desc"${state.sortBy === "confidence_desc" ? " selected" : ""}>Triage confidence</option>
          <option value="title_asc"${state.sortBy === "title_asc" ? " selected" : ""}>Title A-Z</option>
        </select>
      </label>
      <button id="reset-filters" type="button">Clear filters</button>
    </div>
    ${
      tagGroups
        ? `<details class="filter-collapse"><summary>Filter by tags</summary><p class="small filter-help">OR within each category, AND across categories.</p>${tagGroups}</details>`
        : ""
    }
  `;

  const sortSelect = controls.querySelector("#sort-select");
  if (sortSelect) {
    sortSelect.addEventListener("change", (event) => {
      state.sortBy = String(event.target.value || "published_desc");
      renderResults(app, state);
    });
  }
  const resetBtn = controls.querySelector("#reset-filters");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      state.sortBy = "published_desc";
      for (const category of TAG_ORDER) {
        state.selectedTags[category].clear();
      }
      renderMonthControls(app, state);
      renderResults(app, state);
    });
  }
  bindTagCheckboxes(controls, state, app);
}

function renderResults(app, state) {
  const results = app.querySelector("#results");
  const meta = app.querySelector("#results-meta");
  if (!results || !meta) {
    return;
  }
  renderFeaturedNullState(app, state);
  if (!results.hasAttribute("data-testid")) {
    results.setAttribute("data-testid", "results-list");
  }
  if (!meta.hasAttribute("data-testid")) {
    meta.setAttribute("data-testid", "results-meta");
  }

  const hasAnyActiveFilter =
    !!state.modality ||
    hasTagFilters(state) ||
    !!String(state.dateFrom || "").trim() ||
    !!String(state.dateTo || "").trim();
  if (state.view === "explore" && !state.searchTriggered && !hasAnyActiveFilter) {
    meta.textContent = "";
    results.innerHTML = "<p class='empty-state'>Enter a search query above, or pick a tag or date filter below, to explore papers.</p>";
    state.lastFilteredPapers = [];
    syncExploreExportState(app, state);
    return;
  }

  if (state.view === "explore" && state.loading && state.loading.active) {
    meta.textContent = "Searching...";
    results.innerHTML = "<p class='empty-state'>Searching...</p>";
    state.lastFilteredPapers = [];
    syncExploreExportState(app, state);
    return;
  }

  const filtered = filteredPapersForState(state);
  state.lastFilteredPapers = filtered;
  const featuredPaperId = state.view === "month" ? String(state.featuredPaperId || "") : "";

  if (state.view === "month") {
    const baseCount = monthBaseCount(state);
    const kind = state.modality ? `${modalityLabel(state.modality)} papers` : "accepted papers";
    meta.textContent = `Showing ${filtered.length} of ${baseCount} ${kind} for ${monthDisplayLabel(state.month)}.`;
  } else {
    meta.textContent = `${filtered.length} ${state.modality ? `${modalityLabel(state.modality)} ` : ""}results`;
  }

  if (!filtered.length) {
    const monthKey = state.view === "month" ? state.month : state.selectedMonth;
    const noFilters =
      !state.query && !hasTagFilters(state) && !String(state.dateFrom || "").trim() && !String(state.dateTo || "").trim();
    if (state.modality && noFilters && state.papers.length) {
      results.innerHTML = `<p class="empty-state">No ${esc(modalityLabel(state.modality))} papers ${
        monthKey === "all" ? "match" : `in ${esc(monthDisplayLabel(monthKey))}`
      }. <a href="${esc(withModality(window.location.href, ""))}">Show all brain FMs</a>.</p>`;
    } else if (monthKey === "all" && noFilters) {
      results.innerHTML = "<p class='empty-state'>No accepted papers are available for the selected month set.</p>";
    } else if (monthKey !== "all" && noFilters) {
      results.innerHTML = `<p class="empty-state">${esc(monthEmptyMessage(monthKey, state.monthStats[monthKey]))}</p>`;
    } else {
      results.innerHTML = "<p class='empty-state'>No papers match the current filters.</p>";
    }
    syncExploreExportState(app, state);
    return;
  }

  results.innerHTML = filtered
    .map((paper) => renderPaperCard(paper, state.view, paper.arxiv_id_base === featuredPaperId))
    .join("\n");
  mountArchGraphs(results);
  syncExploreExportState(app, state);
}

function buildVolumeSeries(monthRows, latestMonth) {
  const rows = (Array.isArray(monthRows) ? monthRows : [])
    .filter((row) => row && typeof row === "object" && row.month);
  const byYear = {};
  for (const row of rows) {
    const year = String(row.month).slice(0, 4);
    if (!/^\d{4}$/.test(year)) {
      continue;
    }
    byYear[year] = (byYear[year] || 0) + safeNumber(row?.stats?.accepted, 0);
  }
  const latestYear = String(latestMonth || "").slice(0, 4);
  return Object.keys(byYear)
    .sort((a, b) => a.localeCompare(b))
    .map((year) => ({
      year,
      accepted: byYear[year],
      isCurrent: year === latestYear,
    }));
}

function volumeAxisTicks(maxValue) {
  const max = Math.max(0, Number(maxValue) || 0);
  if (max <= 0) {
    return { axisMax: 1, ticks: [1, 0] };
  }
  const rough = max / 4;
  const mag = Math.pow(10, Math.floor(Math.log10(Math.max(rough, 1))));
  const residual = rough / mag;
  let nice;
  if (residual <= 1.5) {
    nice = 1;
  } else if (residual <= 3) {
    nice = 2;
  } else if (residual <= 7) {
    nice = 5;
  } else {
    nice = 10;
  }
  const step = Math.max(1, nice * mag);
  const axisMax = Math.ceil(max / step) * step;
  const ticks = [];
  for (let value = axisMax; value >= 0 - 1e-9; value -= step) {
    ticks.push(Math.round(value));
  }
  return { axisMax, ticks };
}

function renderVolumeChart(container, series) {
  if (!container) {
    return;
  }
  if (!series.length) {
    container.innerHTML = "";
    container.hidden = true;
    return;
  }
  container.hidden = false;
  const maxAccepted = Math.max(0, ...series.map((item) => item.accepted));
  const { axisMax, ticks } = volumeAxisTicks(maxAccepted);
  const axisLabels = ticks
    .map((tick) => `<span class="volume-y-tick">${esc(String(tick))}</span>`)
    .join("");
  const gridLines = ticks
    .map((tick, index) => {
      const lineClass = index === ticks.length - 1 ? "volume-grid-line volume-grid-baseline" : "volume-grid-line";
      return `<span class="${lineClass}" data-tick="${esc(String(tick))}"></span>`;
    })
    .join("");
  const bars = series
    .map((item) => {
      const heightPct = axisMax > 0 ? (item.accepted / axisMax) * 100 : 0;
      const barClass = item.isCurrent ? "volume-bar volume-bar-current" : "volume-bar";
      return `
        <div class="volume-col" title="${esc(item.year)}: ${item.accepted} accepted">
          <div class="${barClass}" style="height:${heightPct.toFixed(2)}%">
            <span class="volume-bar-value">${esc(String(item.accepted))}</span>
          </div>
        </div>
      `;
    })
    .join("");
  const yearLabels = series
    .map((item) => `<span class="volume-year-label">${esc(item.year)}</span>`)
    .join("");
  const ariaCounts = series.map((item) => `${item.year} ${item.accepted}`).join(", ");
  container.innerHTML = `
    <h2 class="volume-chart-title">Accepted papers over time</h2>
    <p class="small volume-chart-subtitle">Yearly counts from the digest. Current year highlighted.</p>
    <div class="volume-chart-plot" role="img" aria-label="Bar chart of accepted papers per year: ${esc(ariaCounts)}">
      <div class="volume-y-axis" aria-hidden="true">${axisLabels}</div>
      <div class="volume-plot-main">
        <div class="volume-plot-area">
          <div class="volume-grid" aria-hidden="true">${gridLines}</div>
          <div class="volume-bars">${bars}</div>
        </div>
        <div class="volume-x-axis" aria-hidden="true">${yearLabels}</div>
      </div>
    </div>
  `;
}

function renderHome(app, state) {
  const controls = app.querySelector("#home-controls");
  const results = app.querySelector("#home-results");
  const chart = app.querySelector("#volume-chart");
  if (!controls || !results) {
    return;
  }
  controls.innerHTML = "";
  controls.style.display = "none";

  // Under a modality view each month counts only that modality's papers and
  // shows its featured paper only when the pick belongs to that modality.
  const modality = state.modality || "";
  const label = modalityLabel(modality);
  const monthRows = state.monthRows.map((row) => {
    if (!modality) {
      return row;
    }
    const featuredMods = asArray(row.featured?.modalities);
    const featuredMatches =
      row.featured && (featuredMods.length ? featuredMods.includes(modality) : modality === "eeg");
    return {
      ...row,
      href: withModality(row.href, modality),
      stats: { ...row.stats, accepted: rowModalityCount(row, modality) },
      featured: featuredMatches ? row.featured : null,
      featuredHidden: Boolean(row.featured && !featuredMatches),
    };
  });
  // Chart uses the full manifest timeline so yearly totals include zero-accept months.
  const rows = monthRows.filter((row) => monthHasPapers(row));
  renderVolumeChart(chart, buildVolumeSeries(monthRows, state.latestMonth));
  if (!rows.length) {
    results.innerHTML = modality
      ? `<p class='empty-state'>No ${esc(label)} papers in the digest yet.</p>`
      : "<p class='empty-state'>No monthly digests to show yet.</p>";
    return;
  }

  const groups = {};
  for (const row of rows) {
    const year = String(row.month).slice(0, 4);
    if (!groups[year]) {
      groups[year] = [];
    }
    groups[year].push(row);
  }
  const years = Object.keys(groups).sort((a, b) => b.localeCompare(a));
  const newestYear = years[0];

  const yearBlocks = years
    .map((year) => {
      const yearPaperCount = groups[year].reduce(
        (total, row) => total + safeNumber(row?.stats?.accepted, 0),
        0,
      );
      const yearCountText = `Total: ${yearPaperCount} ${yearPaperCount === 1 ? "paper" : "papers"}`;
      const cards = groups[year]
        .map((row) => {
          const featured = row.featured;
          const stats = row.stats || {};
          const paperCount = safeNumber(stats.accepted, 0);
          const statsText = `${paperCount} ${paperCount === 1 ? "paper" : "papers"}`;
          const monthLabel = row.month_label || monthDisplayLabel(row.month);
          const monthHref = esc(row.href);
          const featuredHtml =
            featured && featured.title
              ? `
                <div class="featured-paper">
                  <p class="small">Featured paper</p>
                  <p class="featured-title"><a class="featured-paper-link" href="${esc(featured.abs_url || row.href)}">${esc(featured.title)}</a></p>
                  ${featured.one_liner ? `<p class="small">${esc(featured.one_liner)}</p>` : ""}
                </div>
              `
              : row.featuredHidden
              ? `
                <div class="featured-paper featured-paper-empty">
                  <p class="small">This month's featured paper isn't tagged ${esc(label)}.</p>
                </div>
              `
              : `
                <div class="featured-paper featured-paper-empty">
                  <p class="small">No featured paper this month. Check back soon!</p>
                </div>
              `;
          return `
            <article class="month-card" data-month-href="${monthHref}" tabindex="0" role="link" aria-label="Open ${esc(
              monthLabel,
            )} Digest">
              <div class="month-head">
                <h3><a class="month-title-link" href="${monthHref}">${esc(monthLabel)} Digest</a></h3>
                <p class="small month-stats">${esc(statsText)}</p>
              </div>
              ${featuredHtml}
            </article>
          `;
        })
        .join("");
      return `
        <details class="year-block"${year === newestYear ? " open" : ""}>
          <summary class="year-summary"><span>${esc(year)}</span><span class="year-summary-count">${esc(
            yearCountText,
          )}</span></summary>
          <div class="home-month-grid">${cards}</div>
        </details>
      `;
    })
    .join("");
  results.innerHTML = yearBlocks;
  bindMonthCardLinks(results);
}

function bindMonthCardLinks(container) {
  if (container.dataset.monthCardLinksBound === "1") {
    return;
  }
  container.dataset.monthCardLinksBound = "1";

  container.addEventListener("click", (event) => {
    const target = event.target;
    if (!target || typeof target.closest !== "function") {
      return;
    }
    if (target.closest("a.featured-paper-link")) {
      return;
    }
    if (target.closest("a.month-title-link")) {
      return;
    }
    const card = target.closest(".month-card[data-month-href]");
    if (!card || !container.contains(card)) {
      return;
    }
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
      return;
    }
    const href = card.getAttribute("data-month-href");
    if (href) {
      window.location.assign(href);
    }
  });

  container.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!target || typeof target.closest !== "function") {
      return;
    }
    const card = target.closest(".month-card[data-month-href]");
    if (!card || !container.contains(card)) {
      return;
    }
    if (event.key !== "Enter" && event.key !== " ") {
      return;
    }
    event.preventDefault();
    const href = card.getAttribute("data-month-href");
    if (href) {
      window.location.assign(href);
    }
  });
}

async function loadExploreMonthsLazy(app, state, monthRows, view) {
  const rows = Array.isArray(monthRows) ? [...monthRows] : [];
  const concurrency = Math.min(3, Math.max(1, rows.length));
  if (!rows.length) {
    state.loading.active = false;
    renderExploreControls(app, state);
    renderResults(app, state);
    return;
  }

  async function worker() {
    while (rows.length) {
      const item = rows.shift();
      if (!item || typeof item !== "object") {
        continue;
      }
      const monthKey = String(item.month || "");
      const monthRev = normalizeMonthRev(item.month_rev);
      let payload = parseMonthPayload({}, monthKey);
      try {
        payload = await loadMonthPayloadCached({
          month: monthKey,
          jsonPath: item.json_path,
          view,
          monthRev,
        });
      } catch (_err) {
        payload = parseMonthPayload({}, monthKey);
        state.loading.failed += 1;
      }
      if (monthKey) {
        state.monthStats[monthKey] = payload.stats;
      }
      if (payload.papers.length) {
        state.papers.push(...payload.papers);
      }
      state.loading.loaded += 1;
      noteMonthLoadedForRun();
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => worker()));
  state.loading.active = false;
  renderExploreControls(app, state);
  renderResults(app, state);
}

async function runExploreSearch(app, state, { commitQuery = true } = {}) {
  if (!state || state.view !== "explore") {
    return;
  }
  if (state.loading && state.loading.active) {
    return;
  }
  if (commitQuery) {
    state.query = norm(state.queryRaw);
  }
  state.searchTriggered = true;
  state.papers = [];
  state.loading.active = true;
  state.loading.total = state.monthRows.length;
  state.loading.loaded = 0;
  state.loading.failed = 0;
  startMonthSearchRun(state.monthRows.length);
  renderResults(app, state);
  try {
    await loadExploreMonthsLazy(app, state, state.monthRows, "explore");
  } finally {
    finalizeMonthSearchRun();
  }
}

async function setupDigestApp() {
  const app = document.getElementById("digest-app");
  if (!app) {
    return false;
  }
  const view = String(app.dataset.view || "home");
  const month = String(app.dataset.month || "");
  const manifestPath = String(app.dataset.manifestJson || "data/months.json");
  const monthJsonPath = String(app.dataset.monthJson || "");
  const fallbackMonths = parseFallbackMonths(app.dataset.fallbackMonths || "[]");

  if (view === "models") {
    await renderModelsGallery(app);
    return true;
  }

  let manifest = normalizeManifest(null, fallbackMonths);
  try {
    const rawManifest = await fetchJson(manifestPath);
    manifest = normalizeManifest(rawManifest, fallbackMonths);
  } catch (_err) {
    manifest = normalizeManifest(null, fallbackMonths);
  }

  const manifestTotals = manifestModalityTotals(manifest.months);

  if (view === "home") {
    const state = {
      view,
      modality: readModalityFromUrl(),
      monthRows: manifest.months,
      latestMonth: manifest.latest || (manifest.months[0] && manifest.months[0].month) || "",
    };
    if (typeof window !== "undefined") {
      window.__digestAppState = state;
    }
    syncModalityChrome(state.modality, manifestTotals);
    renderHome(app, state);
    bindModalityNav((modality) => {
      state.modality = modality;
      syncModalityChrome(modality, manifestTotals);
      renderHome(app, state);
    });
    return true;
  }

  const monthStats = {};
  for (const item of manifest.months) {
    if (item && typeof item === "object" && item.month) {
      monthStats[item.month] = normalizeStats(item.stats, []);
    }
  }

  const papers = [];
  let featuredPaperId = "";
  let hasFeaturedPaperId = false;
  if (view === "month") {
    const initialMonthRow = manifest.months.find((item) => item && item.month === month);
    const monthRev = normalizeMonthRev(initialMonthRow?.month_rev);
    let monthPayload = parseMonthPayload({}, month);
    if (monthJsonPath) {
      try {
        monthPayload = await loadMonthPayloadCached({
          month,
          jsonPath: monthJsonPath,
          view,
          monthRev,
        });
      } catch (_err) {
        monthPayload = parseMonthPayload({}, month);
      }
    }
    const monthKey = monthPayload.month || month;
    monthStats[monthKey] = monthPayload.stats;
    papers.push(...monthPayload.papers);
    if (monthPayload.has_featured_paper_id) {
      hasFeaturedPaperId = true;
      featuredPaperId =
        monthPayload.featured_paper_id === null
          ? ""
          : String(monthPayload.featured_paper_id || "").trim();
    }
  }

  const state = {
    view: view === "all" ? "explore" : view,
    modality: readModalityFromUrl(),
    month,
    monthRows: manifest.months,
    monthStats,
    papers,
    queryRaw: "",
    query: "",
    dateFrom: "",
    dateTo: "",
    sortBy: "published_desc",
    selectedMonth: view === "month" ? month : "all",
    featuredPaperId,
    hasFeaturedPaperId,
    lastFilteredPapers: [],
    searchTriggered: view === "month",
    selectedTags: Object.fromEntries(TAG_ORDER.map((category) => [category, new Set()])),
    loading:
      view === "month"
        ? null
        : {
            active: false,
            total: manifest.months.length,
            loaded: 0,
            failed: 0,
          },
  };

  if (typeof window !== "undefined") {
    window.__digestAppState = state;
  }

  // Month pages count pills from the month's own papers; search counts
  // across the whole archive from the manifest.
  const pillTotals = () => (state.view === "month" ? paperModalityTotals(state.papers) : manifestTotals);
  syncModalityChrome(state.modality, pillTotals());
  if (state.view === "month") {
    renderMonthControls(app, state);
    renderResults(app, state);
  } else {
    renderExploreControls(app, state);
    renderResults(app, state);
    if (state.modality) {
      void runExploreSearch(app, state, { commitQuery: false });
    }
  }
  bindModalityNav((modality) => {
    state.modality = modality;
    syncModalityChrome(modality, pillTotals());
    if (state.view === "month") {
      renderMonthControls(app, state);
      renderResults(app, state);
    } else if (modality && state.papers.length === 0 && !state.searchTriggered) {
      void runExploreSearch(app, state, { commitQuery: false });
    } else {
      renderResults(app, state);
    }
  });
  return true;
}

if (typeof window !== "undefined") {
  window.__digestTestHooks = {
    loadMonthPayloadForTest: (args) => loadMonthPayloadCached(args),
    getCacheStats: () => currentMonthCacheStats(),
    getCacheEntryCounts: () => currentMonthCacheEntryCounts(),
    buildCurrentCsvForTest: () => buildResultsCsv(window.__digestAppState?.lastFilteredPapers || []),
    buildVolumeSeriesForTest: (monthRows, latestMonth) => buildVolumeSeries(monthRows, latestMonth),
    volumeAxisTicksForTest: (maxValue) => volumeAxisTicks(maxValue),
    withModalityForTest: (href, modality) => withModality(href, modality),
    clearMemCacheForTest: () => clearMonthMemCache(),
    clearPersistentCacheForTest: () => clearMonthPersistentCache(),
    clearSessionCacheForTest: () => clearMonthSessionCache(),
    resetCacheStatsForTest: () => resetMonthCacheStats(),
  };
}

function setupLegacySearch() {
  const input = document.getElementById("searchBox");
  if (!input) {
    return;
  }
  input.addEventListener("input", () => {
    const q = norm(input.value);
    const cards = document.querySelectorAll(".card");
    for (const card of cards) {
      const hay = norm(card.getAttribute("data-hay"));
      card.style.display = hay.includes(q) ? "" : "none";
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  // Carry the modality across every page's nav links, including pages
  // without the digest app (About, Model Gallery).
  syncModalityChrome(readModalityFromUrl(), null);
  const mounted = await setupDigestApp();
  if (!mounted) {
    setupLegacySearch();
  }
});
