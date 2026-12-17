import gzip
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from eegfm_digest import arxiv_cache
from eegfm_digest.arxiv import ArxivFetchError
from eegfm_digest.arxiv_cache import (
    cache_path,
    load_cached_month,
    month_is_complete,
    query_fingerprint,
    save_cached_month,
)

NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


def _paper(arxiv_id_base: str) -> dict:
    return {"arxiv_id_base": arxiv_id_base, "title": f"T {arxiv_id_base}", "summary": "s", "query_groups": ["eeg"]}


def test_snapshot_round_trip_sorted(tmp_path):
    save_cached_month(tmp_path, "2026-10", 1000, [_paper("2610.2"), _paper("2610.1")], now=NOW)
    loaded = load_cached_month(tmp_path, "2026-10", 1000)
    assert [p["arxiv_id_base"] for p in loaded] == ["2610.1", "2610.2"]
    assert cache_path(tmp_path, "2026-10").name == "2026-10.json.gz"


def test_snapshot_is_ignored_when_query_set_changes(tmp_path, monkeypatch):
    save_cached_month(tmp_path, "2026-10", 1000, [_paper("2610.1")], now=NOW)
    assert load_cached_month(tmp_path, "2026-10", 500) is None
    monkeypatch.setattr(arxiv_cache, "QUERIES", [("eeg", "all:eeg AND all:foundation")])
    assert load_cached_month(tmp_path, "2026-10", 1000) is None


def test_fingerprint_is_stable_and_cap_sensitive():
    assert query_fingerprint(1000) == query_fingerprint(1000)
    assert query_fingerprint(1000) != query_fingerprint(999)


def test_unfinished_month_is_never_snapshotted(tmp_path):
    assert month_is_complete("2026-11", NOW)
    assert not month_is_complete("2026-12", NOW)
    with pytest.raises(ValueError, match="has not ended"):
        save_cached_month(tmp_path, "2026-12", 1000, [], now=NOW)


def test_missing_corrupt_or_mislabelled_snapshot_returns_none(tmp_path):
    assert load_cached_month(tmp_path, "2026-10", 1000) is None
    cache_path(tmp_path, "2026-10").write_bytes(b"not gzip")
    assert load_cached_month(tmp_path, "2026-10", 1000) is None
    save_cached_month(tmp_path, "2026-09", 1000, [_paper("2609.1")], now=NOW)
    # A file renamed to the wrong month must not be trusted.
    cache_path(tmp_path, "2026-09").rename(cache_path(tmp_path, "2026-08"))
    assert load_cached_month(tmp_path, "2026-08", 1000) is None


def test_snapshot_is_gzipped_json(tmp_path):
    path = save_cached_month(tmp_path, "2026-10", 1000, [_paper("2610.1")], now=NOW)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        text = fh.read()
    assert '"fetched_at": "2026-12-17T00:00:00Z"' in text
    assert '"count": 1' in text


def _prefetch_module():
    spec = importlib.util.spec_from_file_location("prefetch_arxiv", Path("scripts/prefetch_arxiv.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prefetch(tmp_path, monkeypatch):
    module = _prefetch_module()
    monkeypatch.delenv("ARXIV_CACHE_DIR", raising=False)
    monkeypatch.delenv("MAX_CANDIDATES", raising=False)
    monkeypatch.setattr(module.time, "sleep", lambda *_a: None)
    # Pretend "now" is 2026-12-17 for the month-complete check.
    monkeypatch.setattr(module, "month_is_complete", lambda m: month_is_complete(m, NOW))
    return module


def test_prefetch_writes_missing_months_and_skips_current_ones(prefetch, tmp_path, monkeypatch):
    fetched: list[str] = []

    def fake_fetch(max_candidates, month, *_a, **_k):  # noqa: ANN001
        fetched.append(month)
        return [_paper(f"{month}.1")]

    monkeypatch.setattr(prefetch, "fetch_month_candidates", fake_fetch)
    monkeypatch.setattr(arxiv_cache, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: NOW)}))
    save_cached_month(tmp_path, "2026-10", 1000, [_paper("old")], now=NOW)

    assert prefetch.main(["--start", "2026-09", "--end", "2026-12", "--cache-dir", str(tmp_path)]) == 0
    # 2026-12 has not ended; 2026-10 already has a current snapshot.
    assert fetched == ["2026-11", "2026-09"]
    assert load_cached_month(tmp_path, "2026-10", 1000)[0]["arxiv_id_base"] == "old"
    assert load_cached_month(tmp_path, "2026-09", 1000)[0]["arxiv_id_base"] == "2026-09.1"

    fetched.clear()
    assert prefetch.main(["--start", "2026-10", "--end", "2026-10", "--cache-dir", str(tmp_path), "--force"]) == 0
    assert fetched == ["2026-10"]


def test_prefetch_stops_on_arxiv_error_and_keeps_finished_months(prefetch, tmp_path, monkeypatch, capsys):
    def fake_fetch(max_candidates, month, *_a, **_k):  # noqa: ANN001
        if month == "2026-10":
            raise ArxivFetchError("arXiv request failed after 7 attempts (status=429)")
        return [_paper(f"{month}.1")]

    monkeypatch.setattr(prefetch, "fetch_month_candidates", fake_fetch)
    monkeypatch.setattr(arxiv_cache, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: NOW)}))

    assert prefetch.main(["--start", "2026-09", "--end", "2026-11", "--cache-dir", str(tmp_path)]) == 1
    assert load_cached_month(tmp_path, "2026-11", 1000) is not None
    assert load_cached_month(tmp_path, "2026-09", 1000) is None
    assert "re-run to resume" in capsys.readouterr().err


def test_prefetch_rejects_mistyped_month_before_fetching(prefetch, monkeypatch):
    monkeypatch.setattr(
        prefetch, "fetch_month_candidates", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no fetch"))
    )
    with pytest.raises(ValueError, match="invalid month"):
        prefetch.main(["--start", "2021-01", "--end", "2026-00"])
