"""Curated featured-paper map (``configs/featured_papers.json``).

The map is the canonical record of manual month picks.  Daily runs rebuild
month digests on a fresh CI checkout where ``outputs/`` is absent, so the
map — not a previous ``outputs/YYYY-MM/digest.json`` — must be the source
that keeps picks from being wiped.  Reading a curated map is not
auto-selection: months without an entry still resolve to ``None``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_FEATURED_PAPERS_PATH = Path("configs/featured_papers.json")


def load_featured_papers_map(path: Path) -> dict[str, str | None]:
    """Month YYYY-MM -> featured arxiv id base or None. Missing file yields {}."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"Invalid featured papers config at {path}: expected object mapping months to ids")
    result: dict[str, str | None] = {}
    for key, value in raw.items():
        month = str(key).strip()
        if not month:
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            result[month] = None
            continue
        result[month] = str(value).strip()
    return result


def resolve_featured_paper(
    month: str,
    triage_rows: list[dict[str, Any]],
    *,
    explicit: str | None = None,
    featured_map_path: Path = DEFAULT_FEATURED_PAPERS_PATH,
    existing_digest_path: Path | None = None,
) -> str | None:
    """Pick the featured id for a month rebuild.

    Precedence: explicit CLI value (validated downstream, so bad ids still
    fail loudly) > curated map > previous local ``digest.json``.  Fallback
    sources are dropped with a warning when the id is not an accepted paper
    for the month, so a stale pick never breaks a daily run.
    """
    if explicit is not None:
        return explicit

    accepted = {
        str(row.get("arxiv_id_base", "")).strip()
        for row in triage_rows
        if str(row.get("decision", "")).strip() == "accept"
    }

    candidate: str | None = None
    source = ""
    try:
        featured_map = load_featured_papers_map(featured_map_path)
    except (OSError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"[featured] could not read {featured_map_path}: {exc}", file=sys.stderr)
        featured_map = {}
    if month in featured_map:
        candidate, source = featured_map[month], str(featured_map_path)
    elif existing_digest_path is not None and existing_digest_path.exists():
        try:
            existing = json.loads(existing_digest_path.read_text(encoding="utf-8"))
            value = existing.get("featured_paper") if isinstance(existing, dict) else None
            candidate = str(value).strip() if value else None
            source = str(existing_digest_path)
        except (OSError, json.JSONDecodeError):
            candidate = None

    if not candidate:
        return None
    if candidate not in accepted:
        print(
            f"[featured] {month}: {candidate} from {source} is not an accepted paper; leaving month unfeatured",
            file=sys.stderr,
        )
        return None
    return candidate
