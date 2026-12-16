import importlib.util
import json
from pathlib import Path

import pytest

from eegfm_digest.llm import LLMRateLimitError
from eegfm_digest.pipeline import MonthRunStats


def _load():
    spec = importlib.util.spec_from_file_location("backfill_months", Path("scripts/backfill_months.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def backfill(tmp_path, monkeypatch):
    module = _load()
    from eegfm_digest.config import load_config

    cfg = load_config()
    from dataclasses import replace

    cfg = replace(cfg, data_dir=tmp_path)
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "triage_cache_version", lambda _cfg: "v-current")
    return module, tmp_path


def _stats(month, triage_failures=0):
    return MonthRunStats(month=month, candidates=3, accepted=1, summarized=1, triage_failures=triage_failures)


def test_month_range_is_newest_first_and_wraps_years(backfill):
    module, _ = backfill
    assert module.month_range_desc("2025-11", "2026-02") == ["2026-02", "2026-01", "2025-12", "2025-11"]
    with pytest.raises(ValueError):
        module.month_range_desc("2026-02", "2025-11")


def test_resume_skips_completed_months_for_same_cache_version(backfill, monkeypatch):
    module, data_dir = backfill
    (data_dir / "backfill_progress.json").write_text(
        json.dumps({"triage_cache_version": "v-current", "completed_months": ["2026-02"]})
    )
    seen = []
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: seen.append(month) or _stats(month))
    assert module.main(["--start", "2026-01", "--end", "2026-02"]) == 0
    assert seen == ["2026-01"]
    saved = json.loads((data_dir / "backfill_progress.json").read_text())
    assert saved["completed_months"] == ["2026-01", "2026-02"]


def test_new_cache_version_restarts_the_pass(backfill, monkeypatch):
    module, data_dir = backfill
    (data_dir / "backfill_progress.json").write_text(
        json.dumps({"triage_cache_version": "v-old", "completed_months": ["2026-02"]})
    )
    seen = []
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: seen.append(month) or _stats(month))
    module.main(["--start", "2026-02", "--end", "2026-02"])
    assert seen == ["2026-02"]


def test_rate_limit_stops_with_error_and_keeps_progress(backfill, monkeypatch):
    module, data_dir = backfill

    def fake_run(_cfg, month):
        if month == "2026-01":
            raise LLMRateLimitError("429")
        return _stats(month)

    monkeypatch.setattr(module, "run_month", fake_run)
    assert module.main(["--start", "2025-12", "--end", "2026-02"]) == 1
    saved = json.loads((data_dir / "backfill_progress.json").read_text())
    assert saved["completed_months"] == ["2026-02"]


def test_months_with_triage_failures_stay_pending(backfill, monkeypatch):
    module, data_dir = backfill
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: _stats(month, triage_failures=2))
    assert module.main(["--start", "2026-02", "--end", "2026-02"]) == 0
    assert not (data_dir / "backfill_progress.json").exists()


def test_budget_stops_before_starting_next_month(backfill, monkeypatch):
    module, _ = backfill
    seen = []
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: seen.append(month) or _stats(month))
    assert module.main(["--start", "2026-01", "--end", "2026-02", "--budget-minutes", "0"]) == 0
    assert seen == []
