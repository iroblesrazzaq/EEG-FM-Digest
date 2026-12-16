"""Shared row/view helpers for triage and PDF state in pipeline outputs."""

from __future__ import annotations

from typing import Any


def empty_pdf_state() -> dict[str, Any]:
    return {
        "downloaded": False,
        "pdf_path": None,
        "text_path": None,
        "extract_meta": None,
    }


MODALITY_CODES: tuple[str, ...] = ("eeg", "meg", "ieeg", "spikes", "fmri", "fnirs")

# Triage rows written before the Brain-FM scope (no ``modalities`` key)
# were judged under EEG-only criteria, so EEG is the correct default.
LEGACY_MODALITIES: tuple[str, ...] = ("eeg",)


def triage_modalities(triage: dict[str, Any] | None) -> list[str]:
    triage = triage or {}
    raw = triage.get("modalities")
    if raw is None:
        return list(LEGACY_MODALITIES)
    if not isinstance(raw, list):
        raw = [raw]
    out: list[str] = []
    for item in raw:
        code = str(item).strip().lower()
        if code in MODALITY_CODES and code not in out:
            out.append(code)
    return out


def is_editorial_triage(triage: dict[str, Any] | None) -> bool:
    reasons = (triage or {}).get("reasons", [])
    return isinstance(reasons, list) and any(str(r).startswith("editorial_override") for r in reasons)


def is_fallback_triage(triage: dict[str, Any] | None) -> bool:
    """True for placeholder rows written when the triage call itself failed.

    These are not model judgments and must be retried, not served from
    cache (API outages had pinned real FM papers as permanent rejects).
    """
    if is_editorial_triage(triage):
        return False
    reasons = (triage or {}).get("reasons", [])
    if not isinstance(reasons, list):
        return False
    return any(
        str(r) in {"triage_json_error", "automatic_reject_fallback"} or str(r).startswith("triage_exception:")
        for r in reasons
    )


def triage_view(triage: dict[str, Any] | None) -> dict[str, Any]:
    triage = triage or {}
    reasons = triage.get("reasons", [])
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    return {
        "decision": triage.get("decision", "reject"),
        "confidence": float(triage.get("confidence", 0.0)),
        "reasons": reasons,
        "modalities": triage_modalities(triage),
    }


def normalize_triage_row(arxiv_id_base: str, result: dict[str, Any]) -> dict[str, Any]:
    reasons = result.get("reasons", [])
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    return {
        "arxiv_id_base": arxiv_id_base,
        "decision": result.get("decision", "reject"),
        "confidence": float(result.get("confidence", 0.0)),
        "reasons": reasons,
        "modalities": triage_modalities(result),
    }
