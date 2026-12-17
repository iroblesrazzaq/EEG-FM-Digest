"""Committed snapshots of per-month arXiv candidates.

arXiv intermittently blocks GitHub-hosted runner IPs (every request 429s
for 30+ minutes), which stalls the history backfill before any LLM work.
``scripts/prefetch_arxiv.py`` fetches finished months from a machine arXiv
does answer and writes one gzipped JSON file per month under
``data/arxiv_cache/``. ``run_month`` reads a snapshot instead of calling
arXiv when ``ARXIV_CACHE_DIR`` is set (the Backfill workflow only).

A snapshot is used only when its fingerprint matches the current query
set (``keywords.QUERIES``, the per-query cap, the date-window scheme), so
a keyword change silently falls back to a live fetch. Only months that
had fully ended when fetched are written: submission dates are fixed after
that, so the candidate set cannot grow.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .arxiv import month_bounds
from .keywords import QUERIES

CACHE_FORMAT_VERSION = 1


def query_fingerprint(max_candidates: int) -> str:
    payload = {
        "format": CACHE_FORMAT_VERSION,
        "queries": [[group, query] for group, query in QUERIES],
        "max_candidates": int(max_candidates),
        # fetch_month_candidates -> fetch_window_candidates submittedDate window.
        "window": "submittedDate-month-v1",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def cache_path(cache_dir: Path, month: str) -> Path:
    return Path(cache_dir) / f"{month}.json.gz"


def month_is_complete(month: str, now: datetime | None = None) -> bool:
    _start, end = month_bounds(month)
    return (now or datetime.now(timezone.utc)) >= end


def load_cached_month(cache_dir: Path, month: str, max_candidates: int) -> list[dict[str, Any]] | None:
    """Return the snapshot's candidates, or None if missing/stale/unreadable."""
    path = cache_path(cache_dir, month)
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, EOFError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("month") != month or payload.get("fingerprint") != query_fingerprint(max_candidates):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    return candidates


def save_cached_month(
    cache_dir: Path,
    month: str,
    max_candidates: int,
    candidates: list[dict[str, Any]],
    now: datetime | None = None,
) -> Path:
    now = now or datetime.now(timezone.utc)
    if not month_is_complete(month, now):
        raise ValueError(f"refusing to snapshot {month}: the month has not ended yet")
    payload = {
        "month": month,
        "fingerprint": query_fingerprint(max_candidates),
        "fetched_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(candidates),
        "candidates": sorted(candidates, key=lambda c: str(c.get("arxiv_id_base", ""))),
    }
    path = cache_path(cache_dir, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # mtime=0: no timestamp in the gzip header (fetched_at is in the payload).
    with open(tmp, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8"))
    tmp.replace(path)
    return path
