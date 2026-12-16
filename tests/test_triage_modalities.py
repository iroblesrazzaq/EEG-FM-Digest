import json
from pathlib import Path

from eegfm_digest.cache_meta import is_triage_cache_usable
from eegfm_digest.row_views import (
    MODALITY_CODES,
    is_fallback_triage,
    normalize_triage_row,
    triage_modalities,
    triage_view,
)


def test_legacy_rows_without_modalities_default_to_eeg():
    legacy = {"decision": "accept", "confidence": 0.9, "reasons": ["a", "b"]}
    assert triage_modalities(legacy) == ["eeg"]
    assert normalize_triage_row("2401.00001", legacy)["modalities"] == ["eeg"]
    assert triage_view(legacy)["modalities"] == ["eeg"]


def test_modalities_are_filtered_and_deduped():
    row = {"modalities": ["fMRI", "eeg", "eeg", "ecg", "spikes"]}
    assert triage_modalities(row) == ["fmri", "eeg", "spikes"]
    assert triage_modalities({"modalities": []}) == []


def test_schema_enum_matches_modality_codes():
    schema = json.loads(Path("schemas/triage.json").read_text())
    assert tuple(schema["properties"]["modalities"]["items"]["enum"]) == MODALITY_CODES


def test_prompt_documents_every_modality_code():
    prompt = Path("prompts/triage.md").read_text()
    for code in MODALITY_CODES:
        assert f'"{code}"' in prompt


def test_fallback_rows_are_never_served_from_cache():
    meta = {"cache_version": "v1"}
    api_failure = {"decision": "reject", "confidence": 0.0, "reasons": ["triage_exception:NotFoundError", "automatic_reject_fallback"]}
    json_failure = {"decision": "reject", "confidence": 0.0, "reasons": ["triage_json_error", "insufficient_valid_output"]}
    judged = {"decision": "reject", "confidence": 0.9, "reasons": ["task-specific", "no pretraining"]}
    assert is_fallback_triage(api_failure) and is_fallback_triage(json_failure)
    assert not is_triage_cache_usable({"data": api_failure, "meta": meta}, "v1")
    assert not is_triage_cache_usable({"data": json_failure, "meta": meta}, "v1")
    assert is_triage_cache_usable({"data": judged, "meta": meta}, "v1")
    assert not is_triage_cache_usable({"data": judged, "meta": meta}, "v2")


def test_editorial_overrides_survive_prompt_changes():
    override = {
        "decision": "accept",
        "confidence": 0.0,
        "reasons": ["editorial_override:featured_recovery", "triage_exception:NotFoundError", "automatic_reject_fallback"],
    }
    assert not is_fallback_triage(override)
    assert is_triage_cache_usable({"data": override, "meta": {"cache_version": "old"}}, "new")


def test_previous_eeg_summaries_stay_cached_after_prompt_generalization():
    from eegfm_digest.cache_meta import COMPATIBLE_SUMMARY_PROMPT_HASHES, is_summary_cache_current

    descriptor = {
        "cache_version": "new",
        "stage": "summary",
        "provider": "google",
        "model": "gemma-4-31b-it",
        "prompt_hash": "brainfm",
        "repair_prompt_hash": "r",
        "schema_hash": "s",
        "stage_logic_version": "20260325-1",
    }
    old_meta = dict(descriptor, cache_version="old", prompt_hash=next(iter(COMPATIBLE_SUMMARY_PROMPT_HASHES)))
    assert is_summary_cache_current(old_meta, descriptor)
    assert not is_summary_cache_current(dict(old_meta, schema_hash="changed"), descriptor)
    assert not is_summary_cache_current(dict(old_meta, prompt_hash="unlisted"), descriptor)
