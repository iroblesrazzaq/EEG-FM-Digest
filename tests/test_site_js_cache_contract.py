from pathlib import Path


def test_site_js_defines_month_cache_primitives():
    site_js = Path("docs/assets/site.js").read_text(encoding="utf-8")
    assert 'const MONTH_CACHE_SCHEMA_VERSION = "v1";' in site_js
    assert 'const MONTH_CACHE_PREFIX = "eegfm:monthPayload";' in site_js
    assert "const monthPayloadMem = new Map();" in site_js
    assert "function buildMonthCacheKey(month, monthRev)" in site_js
    assert "function getMonthPayloadFromCache(month, monthRev)" in site_js
    assert "function setMonthPayloadCache(month, monthRev, payload)" in site_js
    assert "async function loadMonthPayloadCached({ month, jsonPath, view, monthRev })" in site_js
    assert "function currentMonthCacheStats()" in site_js
    assert "window.localStorage" in site_js


def test_site_js_uses_month_cache_loader_in_month_and_search_paths():
    site_js = Path("docs/assets/site.js").read_text(encoding="utf-8")
    assert "payload = await loadMonthPayloadCached({" in site_js
    assert "monthPayload = await loadMonthPayloadCached({" in site_js
    assert "const monthRev = normalizeMonthRev(item.month_rev);" in site_js
    assert "const monthRev = normalizeMonthRev(initialMonthRow?.month_rev);" in site_js


def test_site_js_renders_volume_chart_with_current_year_highlight():
    site_js = Path("docs/assets/site.js").read_text(encoding="utf-8")
    assert "function buildVolumeSeries(monthRows, latestMonth)" in site_js
    assert "function renderVolumeChart(container, series)" in site_js
    assert "volume-bar volume-bar-current" in site_js
    assert 'app.querySelector("#volume-chart")' in site_js
    assert "Yearly counts from the digest. Current year highlighted." in site_js
    assert "function volumeAxisTicks(maxValue)" in site_js
    assert "volume-y-axis" in site_js
    assert "volume-bar-value" in site_js
    assert "Bar chart of accepted papers per year" in site_js
    assert "volumeAxisTicksForTest: (maxValue) => volumeAxisTicks(maxValue)" in site_js
    style_css = Path("docs/assets/style.css").read_text(encoding="utf-8")
    assert ".volume-y-axis" in style_css
    assert "max-width: 56px" not in style_css
    assert "byYear[year] = (byYear[year] || 0) + safeNumber(row?.stats?.accepted, 0)" in site_js
    # Full manifest timeline (modality-mapped copy of state.monthRows), not the
    # visible rows (which drop zero-accept months).
    assert "const monthRows = state.monthRows.map((row) => {" in site_js
    assert "buildVolumeSeries(monthRows, state.latestMonth)" in site_js
    assert "buildVolumeSeries(rows, state.latestMonth)" not in site_js
    assert "buildVolumeSeriesForTest: (monthRows, latestMonth) => buildVolumeSeries(monthRows, latestMonth)" in site_js


def test_site_js_exposes_test_hooks_and_submit_driven_search():
    site_js = Path("docs/assets/site.js").read_text(encoding="utf-8")
    assert "window.__digestTestHooks = {" in site_js
    assert "loadMonthPayloadForTest: (args) => loadMonthPayloadCached(args)" in site_js
    assert "getCacheStats: () => currentMonthCacheStats()" in site_js
    assert "getCacheEntryCounts: () => currentMonthCacheEntryCounts()" in site_js
    assert "buildCurrentCsvForTest: () => buildResultsCsv(window.__digestAppState?.lastFilteredPapers || [])" in site_js
    assert "clearMemCacheForTest: () => clearMonthMemCache()" in site_js
    assert "clearPersistentCacheForTest: () => clearMonthPersistentCache()" in site_js
    assert "clearSessionCacheForTest: () => clearMonthSessionCache()" in site_js
    assert "function collectExploreTagOptions(state)" in site_js
    assert "Object.keys(TAG_LABELS[category] || {})" in site_js
    assert 'id="search-run-btn"' in site_js
    assert 'id="export-results-btn"' in site_js
    assert 'placeholder="title, author, summary"' in site_js
    assert 'placeholder="title, author, summary, tags"' not in site_js
    assert "void runExploreSearch(app, state);" in site_js
    assert "await loadExploreMonthsLazy(app, state, state.monthRows, \"explore\");" in site_js
    assert "void loadExploreMonthsLazy(app, state, manifest.months, view);" not in site_js
    assert 'meta.textContent = "Searching...";' in site_js
    assert 'meta.textContent = `${filtered.length} ${state.modality ? `${modalityLabel(state.modality)} ` : ""}results`;' in site_js
    assert "Showing ${filtered.length} of ${baseCount} accepted papers ${scopeLabel}.${loadingMeta}" not in site_js
    assert "const loadingMeta =" not in site_js
    assert "const legacySession = monthStorage(\"session\");" in site_js
    assert "local.setItem(key, JSON.stringify(migratedPayload));" in site_js
    assert "legacySession.removeItem(key);" in site_js
    assert "removeCorrupt();" in site_js
    assert "local.removeItem(key);" in site_js
    assert "last_run:" in site_js
    assert "cumulative," in site_js
