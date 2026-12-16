#!/usr/bin/env python3
"""Re-run a range of months through ``run_month``, newest first, resumably.

Progress lives in ``data/backfill_progress.json`` keyed by the triage cache
version, so a re-dispatch skips months already completed under the current
prompt/schema/model and a future prompt change starts a fresh pass.

Stops (non-zero exit) on ``LLMRateLimitError`` / ``ArxivFetchError`` so the
caller can commit partial SQLite progress; stops cleanly (exit 0) when the
time budget is spent.  Prints a remaining-months summary either way.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegfm_digest.arxiv import ArxivFetchError  # noqa: E402
from eegfm_digest.config import Config, load_config  # noqa: E402
from eegfm_digest.db import DigestDB  # noqa: E402
from eegfm_digest.llm import LLMCallConfig, LLMRateLimitError, provider_base_url  # noqa: E402
from eegfm_digest.pipeline import run_month  # noqa: E402
from eegfm_digest.row_views import is_fallback_triage  # noqa: E402
from eegfm_digest.stage_context import load_triage_stage_context  # noqa: E402

PROGRESS_FILE = "backfill_progress.json"


def month_range_desc(start: str, end: str) -> list[str]:
    """Inclusive YYYY-MM range from ``end`` down to ``start``."""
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


def triage_cache_version(cfg: Config) -> str:
    llm_cfg = LLMCallConfig(
        provider=cfg.llm_provider,
        api_key="",
        model=cfg.llm_model_triage,
        temperature=cfg.llm_temperature_triage,
        max_output_tokens=cfg.llm_max_output_tokens_triage,
        base_url=provider_base_url(cfg.llm_provider),
    )
    return str(load_triage_stage_context(llm_cfg).descriptor["cache_version"])


def placeholder_triage_ids(cfg: Config, month: str) -> list[str]:
    """This run's candidates whose stored triage is a failed-call placeholder.

    ``run_month`` counts only raised exceptions as triage failures; a
    ``triage_json_error`` reject is returned, persisted, and retried only
    when the month runs again.  Daily runs never revisit old months, so the
    backfill must not mark such a month complete.  Scoped to the candidates
    ``run_month`` just wrote, so a stale placeholder for a paper the current
    query no longer returns cannot pin a month as pending forever.
    """
    raw_path = cfg.output_dir / month / "arxiv_raw.json"
    try:
        candidates = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    candidate_ids = {str(c.get("arxiv_id_base", "")) for c in candidates if isinstance(c, dict)}
    db = DigestDB(cfg.data_dir / "digest.sqlite")
    try:
        rows = db.list_triage_for_month(month)
    finally:
        db.close()
    return sorted(
        str(row.get("arxiv_id_base", ""))
        for row in rows
        if str(row.get("arxiv_id_base", "")) in candidate_ids and is_fallback_triage(row)
    )


def load_progress(path: Path, cache_version: str) -> set[str]:
    if not path.exists():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(raw, dict) or raw.get("triage_cache_version") != cache_version:
        return set()
    return {str(m) for m in raw.get("completed_months", [])}


def save_progress(path: Path, cache_version: str, completed: set[str]) -> None:
    payload = {"triage_cache_version": cache_version, "completed_months": sorted(completed)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="oldest month, YYYY-MM")
    parser.add_argument("--end", required=True, help="newest month, YYYY-MM")
    parser.add_argument("--budget-minutes", type=float, default=270.0)
    args = parser.parse_args(argv)

    cfg = load_config()
    version = triage_cache_version(cfg)
    progress_path = cfg.data_dir / PROGRESS_FILE
    completed = load_progress(progress_path, version)
    months = month_range_desc(args.start, args.end)
    todo = [m for m in months if m not in completed]
    print(f"[backfill] {len(months)} months in range, {len(todo)} remaining (triage cache {version[:12]})")

    deadline = time.monotonic() + args.budget_minutes * 60
    exit_code = 0
    for month in todo:
        if time.monotonic() >= deadline:
            print(f"[backfill] time budget spent before {month}; re-dispatch to continue")
            break
        started = time.monotonic()
        try:
            stats = run_month(cfg, month)
        except (LLMRateLimitError, ArxivFetchError) as exc:
            print(f"[backfill] stopping at {month}: {type(exc).__name__}: {exc}", file=sys.stderr)
            exit_code = 1
            break
        summary = (
            f"candidates={stats.candidates} accepted={stats.accepted} summarized={stats.summarized} "
            f"triage_failures={stats.triage_failures} summary_failures={stats.summary_failures}"
        )
        placeholders = placeholder_triage_ids(cfg, month)
        if stats.triage_failures or placeholders:
            # Daily runs never revisit old months, so leave it for the next
            # dispatch; cached rows make the retry cheap.
            detail = f" placeholder_triage={','.join(placeholders)}" if placeholders else ""
            print(f"[backfill] {month} incomplete in {time.monotonic() - started:.0f}s: {summary}{detail}")
            continue
        completed.add(month)
        save_progress(progress_path, version, completed)
        print(f"[backfill] {month} done in {time.monotonic() - started:.0f}s: {summary}")

    remaining = [m for m in months if m not in completed]
    print(f"[backfill] remaining months: {len(remaining)}" + (f" ({remaining[0]} .. {remaining[-1]})" if remaining else ""))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
