"""Modality as a first-class view: header pills, ?modality= URLs, entry pages.

Builds a small site with the real page templates (so the header modality bar
is the production one) and real manifest code, then drives it in Playwright.
"""

from __future__ import annotations

import json
import shutil
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from e2e.search_helpers import _paper
from eegfm_digest.site import update_home
from eegfm_digest.site_templates import render_month_page

pytest_plugins = ["e2e.search_helpers"]


TAGS = {"paper_type": ["new-model"], "backbone": ["transformer"]}


def _row(arxiv_id, title, month, modalities, published):
    row = _paper(arxiv_id, title, month, TAGS, f"{title} one-liner.", published)
    row["modalities"] = modalities
    row["triage"]["modalities"] = modalities
    return row


def _build(root: Path) -> None:
    shutil.copytree(Path("docs/assets"), root / "assets")
    months = {
        "2025-01": {
            "featured_paper_id": "2501.00001",
            "papers": [
                _row("2501.00001", "Alpha EEG Model", "2025-01", ["eeg"], "2025-01-10"),
                _row("2501.00002", "Beta fMRI Model", "2025-01", ["fmri"], "2025-01-12"),
            ],
        },
        "2025-02": {
            "featured_paper_id": "2502.00001",
            "papers": [
                _row("2502.00001", "Gamma Spiking Model", "2025-02", ["spikes"], "2025-02-03"),
                _row("2502.00002", "Delta Scalp+Intracranial Model", "2025-02", ["eeg", "ieeg"], "2025-02-05"),
            ],
        },
    }
    for month, data in months.items():
        month_dir = root / "digest" / month
        month_dir.mkdir(parents=True)
        payload = {
            "month": month,
            "featured_paper_id": data["featured_paper_id"],
            "stats": {"candidates": 5, "accepted": len(data["papers"]), "summarized": len(data["papers"])},
            "top_picks": [],
            "papers": data["papers"],
        }
        (month_dir / "papers.json").write_text(json.dumps(payload), encoding="utf-8")
        (month_dir / "index.html").write_text(render_month_page(month, [], {}, {}), encoding="utf-8")
    update_home(root)


@pytest.fixture(scope="module")
def modality_site(tmp_path_factory):
    root = tmp_path_factory.mktemp("modality_site")
    _build(root)
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"root": root, "base_url": f"http://127.0.0.1:{server.server_port}"}
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


@pytest.fixture
def page(browser):
    context = browser.new_context()
    try:
        yield context.new_page()
    finally:
        context.close()


def _visible_month_cards(page):
    return page.eval_on_selector_all(
        ".month-card",
        "cards => cards.filter(c => c.offsetParent).map(c => c.querySelector('.month-title-link').textContent)",
    )


def test_manifest_carries_per_modality_counts(modality_site):
    manifest = json.loads((modality_site["root"] / "data" / "months.json").read_text())
    feb = next(row for row in manifest["months"] if row["month"] == "2025-02")
    assert feb["modality_counts"] == {"eeg": 1, "meg": 0, "ieeg": 1, "spikes": 1, "fmri": 0, "fnirs": 0}
    assert feb["featured"]["modalities"] == ["spikes"]


def test_home_modality_url_filters_months_counts_and_branding(page, modality_site):
    page.goto(f"{modality_site['base_url']}/index.html?modality=fmri", wait_until="networkidle")
    page.wait_for_selector(".month-card")
    assert _visible_month_cards(page) == ["January 2025 Digest"]
    card = page.locator(".month-card").first
    assert card.locator(".month-stats").inner_text() == "1 paper"
    # Jan's featured pick is the EEG paper, so the fMRI view does not show it.
    assert "isn't tagged fMRI" in card.inner_text()
    assert card.locator(".month-title-link").get_attribute("href") == "digest/2025-01/index.html?modality=fmri"
    active = page.locator(".modality-pill.active")
    assert active.get_attribute("data-modality") == "fmri"
    assert active.locator(".modality-pill-count").inner_text() == "1"
    assert page.locator(".site-title-link").inner_text() == "fMRI Foundation Model Digest"
    assert page.title() == "fMRI-FM Digest"
    assert page.locator(".site-nav-link", has_text="Search").get_attribute("href") == "explore/index.html?modality=fmri"


def test_home_pill_switches_view_in_place(page, modality_site):
    page.goto(f"{modality_site['base_url']}/index.html", wait_until="networkidle")
    page.wait_for_selector(".month-card")
    assert page.locator(".modality-pill.active").get_attribute("data-modality") == ""
    assert page.locator(".modality-pill[data-modality=''] .modality-pill-count").inner_text() == "4"
    page.locator(".modality-pill[data-modality='spikes']").click()
    page.wait_for_url("**/index.html?modality=spikes")
    assert _visible_month_cards(page) == ["February 2025 Digest"]
    assert "Gamma Spiking Model" in page.locator(".month-card").first.inner_text()
    page.locator(".modality-pill[data-modality='']").click()
    page.wait_for_function("() => !location.search.includes('modality')")
    assert _visible_month_cards(page) == ["February 2025 Digest", "January 2025 Digest"]
    assert page.locator(".site-title-link").inner_text() == "Brain Foundation Model Digest"


def test_month_page_modality_view_and_reset(page, modality_site):
    page.goto(f"{modality_site['base_url']}/digest/2025-02/index.html?modality=ieeg", wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('.paper-card').length === 1")
    assert "Delta Scalp+Intracranial Model" in page.locator(".paper-card h3").first.inner_text()
    assert page.get_by_test_id("results-meta").inner_text() == "Showing 1 of 1 iEEG / ECoG papers for February 2025."
    assert page.get_by_test_id("featured-empty-card").inner_text().strip() == "This month's featured paper isn't tagged iEEG / ECoG."
    # Pill counts on a month page are that month's papers.
    assert page.locator(".modality-pill[data-modality='eeg'] .modality-pill-count").inner_text() == "1"
    # Modality lives in the header now, not in the tag checkboxes.
    assert page.locator("input[data-tag-category='modality']").count() == 0
    page.locator(".modality-pill[data-modality='']").click()
    page.wait_for_function("() => document.querySelectorAll('.paper-card').length === 2")
    assert page.get_by_test_id("featured-empty-card").count() == 0
    assert "modality" not in page.url


def test_explore_modality_url_loads_matching_papers(page, modality_site):
    page.goto(f"{modality_site['base_url']}/explore/index.html?modality=eeg", wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('.paper-card').length === 2")
    titles = page.locator(".paper-card h3").all_inner_texts()
    assert sorted(titles) == ["Alpha EEG Model", "Delta Scalp+Intracranial Model"]
    assert page.get_by_test_id("results-meta").inner_text() == "2 EEG results"


def test_modality_entry_page_redirects(page, modality_site):
    page.goto(f"{modality_site['base_url']}/fmri/", wait_until="networkidle")
    page.wait_for_selector(".month-card")
    assert page.url.endswith("/index.html?modality=fmri")
    assert page.locator(".modality-pill.active").get_attribute("data-modality") == "fmri"


def test_with_modality_preserves_other_params_and_hash(page, modality_site):
    page.goto(f"{modality_site['base_url']}/index.html", wait_until="networkidle")
    hook = "([href, m]) => window.__digestTestHooks.withModalityForTest(href, m)"
    assert page.evaluate(hook, ["digest/2025-01/index.html#x", "eeg"]) == "digest/2025-01/index.html?modality=eeg#x"
    assert page.evaluate(hook, ["a.html?q=1&modality=meg", "fmri"]) == "a.html?q=1&modality=fmri"
    assert page.evaluate(hook, ["a.html?modality=meg#h", ""]) == "a.html#h"
    assert page.evaluate(hook, ["mailto:x@y.z", "eeg"]) == "mailto:x@y.z"
    assert page.evaluate(hook, ["https://github.com/o/r", "eeg"]) == "https://github.com/o/r"
