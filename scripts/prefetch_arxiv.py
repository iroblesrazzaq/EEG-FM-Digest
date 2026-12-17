#!/usr/bin/env python3
"""Snapshot per-month arXiv candidates for the Backfill workflow.

arXiv intermittently blocks GitHub-hosted runner IPs, so run this from a
machine arXiv answers (e.g. your laptop), then commit ``data/arxiv_cache/``.
The Backfill workflow sets ``ARXIV_CACHE_DIR`` and reads these snapshots
instead of calling arXiv.

Resumable: months whose snapshot matches the current query fingerprint are
skipped (``--force`` refetches). Months that have not ended are never
written. Uses the same ``fetch_month_candidates`` call and ``MAX_CANDIDATES``
as ``run_month``, paced at arXiv's one-request-per-3s guideline.

    python scripts/prefetch_arxiv.py --start 2021-01 --end 2026-11
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegfm_digest.arxiv import ArxivFetchError, fetch_month_candidates  # noqa: E402
from eegfm_digest.arxiv_cache import (  # noqa: E402
    load_cached_month,
    month_is_complete,
    save_cached_month,
)
from eegfm_digest.config import load_config  # noqa: E402

DEFAULT_CACHE_DIR = Path("data/arxiv_cache")


def month_range_desc(start: str, end: str) -> list[str]:
    sy, sm = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError(f"start {start} is after end {end}")
    months: list[str] = []
    y, m = ey, em
    while (y, m) >= (sy, sm):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return months


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help="oldest month, YYYY-MM")
    parser.add_argument("--end", required=True, help="newest month, YYYY-MM")
    parser.add_argument("--cache-dir", type=Path, default=None, help=f"default: $ARXIV_CACHE_DIR or {DEFAULT_CACHE_DIR}")
    parser.add_argument("--force", action="store_true", help="refetch months that already have a current snapshot")
    parser.add_argument("--rate-limit-seconds", type=float, default=3.0)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--retry-backoff-seconds", type=float, default=15.0)
    args = parser.parse_args(argv)

    cfg = load_config()
    cache_dir = args.cache_dir or cfg.arxiv_cache_dir or DEFAULT_CACHE_DIR
    months = month_range_desc(args.start, args.end)
    written = skipped = 0
    for month in months:
        if not month_is_complete(month):
            print(f"[prefetch] {month}: not finished yet; skipping")
            skipped += 1
            continue
        if not args.force and load_cached_month(cache_dir, month, cfg.max_candidates) is not None:
            skipped += 1
            continue
        started = time.monotonic()
        try:
            candidates = fetch_month_candidates(
                cfg.max_candidates,
                month,
                args.rate_limit_seconds,
                connect_timeout_seconds=cfg.arxiv_connect_timeout_seconds,
                read_timeout_seconds=cfg.arxiv_read_timeout_seconds,
                retries=args.retries,
                retry_backoff_seconds=args.retry_backoff_seconds,
            )
        except ArxivFetchError as exc:
            print(f"[prefetch] stopping at {month}: {exc}; re-run to resume", file=sys.stderr)
            print(f"[prefetch] wrote {written}, skipped {skipped}, {len(months) - written - skipped} left")
            return 1
        path = save_cached_month(cache_dir, month, cfg.max_candidates, candidates)
        written += 1
        print(f"[prefetch] {month}: {len(candidates)} candidates -> {path} ({time.monotonic() - started:.0f}s)", flush=True)
        time.sleep(args.rate_limit_seconds)
    print(f"[prefetch] done: wrote {written}, skipped {skipped} of {len(months)} months in {cache_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
