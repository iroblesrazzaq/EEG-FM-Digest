from __future__ import annotations

import hashlib
import json
from typing import Any

TRIAGE_STAGE_LOGIC_VERSION = "20261215-brainfm"
SUMMARY_STAGE_LOGIC_VERSION = "20260325-1"

# Earlier summarize.md hashes whose summaries remain valid under the current
# prompt.  e642cef3…: EEG-only wording, superseded by the modality-aware
# Brain-FM prompt (same schema, same fields); EEG summaries need no redo.
COMPATIBLE_SUMMARY_PROMPT_HASHES: frozenset[str] = frozenset(
    {"e642cef321d3dc649961cfbf294f635a0ddbc3a6b929b9cfb5b86a183a234812"}
)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_json(payload: Any) -> str:
    return _hash_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def build_stage_descriptor(
    *,
    stage: str,
    provider: str,
    model: str,
    prompt_template: str,
    repair_template: str,
    schema: dict[str, Any],
    stage_logic_version: str,
) -> dict[str, Any]:
    prompt_hash = _hash_text(prompt_template)
    repair_prompt_hash = _hash_text(repair_template)
    schema_hash = _hash_json(schema)
    cache_version = _hash_json(
        {
            "stage": stage,
            "provider": provider,
            "model": model,
            "prompt_hash": prompt_hash,
            "repair_prompt_hash": repair_prompt_hash,
            "schema_hash": schema_hash,
            "stage_logic_version": stage_logic_version,
        }
    )
    return {
        "stage": stage,
        "provider": provider,
        "model": model,
        "cache_version": cache_version,
        "prompt_hash": prompt_hash,
        "repair_prompt_hash": repair_prompt_hash,
        "schema_hash": schema_hash,
        "stage_logic_version": stage_logic_version,
    }


def build_stage_metadata(
    descriptor: dict[str, Any],
    *,
    repair_used: bool,
    updated_at_source: str | None = None,
) -> dict[str, Any]:
    metadata = dict(descriptor)
    metadata["repair_used"] = bool(repair_used)
    if updated_at_source:
        metadata["updated_at_source"] = updated_at_source
    return metadata


def is_cache_current(metadata: dict[str, Any] | None, cache_version: str) -> bool:
    if not isinstance(metadata, dict):
        return False
    return str(metadata.get("cache_version", "")).strip() == cache_version


def is_triage_cache_usable(cached: dict[str, Any] | None, cache_version: str) -> bool:
    """Whether a cached triage record can be reused instead of calling the LLM.

    Editorial overrides survive prompt/schema changes; placeholder rows
    from failed calls never count as cached.
    """
    from .row_views import is_editorial_triage, is_fallback_triage

    if not isinstance(cached, dict):
        return False
    data = cached.get("data")
    if is_editorial_triage(data):
        return True
    if is_fallback_triage(data):
        return False
    return is_cache_current(cached.get("meta"), cache_version)


def is_summary_cache_current(metadata: dict[str, Any] | None, descriptor: dict[str, Any]) -> bool:
    """Exact cache-version match, or a summary from a prompt revision listed in
    ``COMPATIBLE_SUMMARY_PROMPT_HASHES`` with every other cache field unchanged."""
    if is_cache_current(metadata, str(descriptor.get("cache_version", ""))):
        return True
    if not isinstance(metadata, dict):
        return False
    if str(metadata.get("prompt_hash", "")) not in COMPATIBLE_SUMMARY_PROMPT_HASHES:
        return False
    keys = ("stage", "provider", "model", "repair_prompt_hash", "schema_hash", "stage_logic_version")
    return all(str(metadata.get(k, "")) == str(descriptor.get(k, "")) for k in keys)
