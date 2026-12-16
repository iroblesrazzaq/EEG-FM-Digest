import json

from eegfm_digest.featured import resolve_featured_paper

TRIAGE = [
    {"arxiv_id_base": "2606.00001", "decision": "accept"},
    {"arxiv_id_base": "2606.00002", "decision": "reject"},
]


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_map_survives_missing_outputs_digest(tmp_path):
    fmap = _write(tmp_path / "featured.json", {"2026-06": "2606.00001"})
    got = resolve_featured_paper(
        "2026-06", TRIAGE, featured_map_path=fmap, existing_digest_path=tmp_path / "absent.json"
    )
    assert got == "2606.00001"


def test_explicit_wins_over_map(tmp_path):
    fmap = _write(tmp_path / "featured.json", {"2026-06": "2606.00001"})
    got = resolve_featured_paper("2026-06", TRIAGE, explicit="2606.09999", featured_map_path=fmap)
    assert got == "2606.09999"  # validated later by build_digest


def test_map_entry_beats_existing_digest(tmp_path):
    fmap = _write(tmp_path / "featured.json", {"2026-06": None})
    digest = _write(tmp_path / "digest.json", {"featured_paper": "2606.00001"})
    assert resolve_featured_paper("2026-06", TRIAGE, featured_map_path=fmap, existing_digest_path=digest) is None


def test_existing_digest_used_when_month_not_in_map(tmp_path):
    fmap = _write(tmp_path / "featured.json", {})
    digest = _write(tmp_path / "digest.json", {"featured_paper": "2606.00001"})
    got = resolve_featured_paper("2026-06", TRIAGE, featured_map_path=fmap, existing_digest_path=digest)
    assert got == "2606.00001"


def test_unaccepted_fallback_is_dropped_not_raised(tmp_path, capsys):
    fmap = _write(tmp_path / "featured.json", {"2026-06": "2606.00002"})
    assert resolve_featured_paper("2026-06", TRIAGE, featured_map_path=fmap) is None
    assert "not an accepted paper" in capsys.readouterr().err
