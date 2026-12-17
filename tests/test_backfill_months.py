import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from eegfm_digest.db import DigestDB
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

    cfg = replace(cfg, data_dir=tmp_path, output_dir=tmp_path / "outputs")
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


def _seed_month(data_dir, month, candidate_ids, triage_rows):
    """Write run_month's candidate list and stored triage rows for ``month``."""
    out = data_dir / "outputs" / month
    out.mkdir(parents=True, exist_ok=True)
    (out / "arxiv_raw.json").write_text(json.dumps([{"arxiv_id_base": i} for i in candidate_ids]))
    db = DigestDB(data_dir / "digest.sqlite")
    try:
        for row in triage_rows:
            db.upsert_triage(month, row)
    finally:
        db.close()


def _triage(arxiv_id, decision="reject", reasons=("off-topic", "no pretraining")):
    return {"arxiv_id_base": arxiv_id, "decision": decision, "confidence": 0.9, "reasons": list(reasons)}


def test_month_with_placeholder_triage_for_candidate_stays_pending(backfill, monkeypatch, capsys):
    module, data_dir = backfill
    _seed_month(
        data_dir,
        "2026-02",
        ["2602.00001", "2602.00002"],
        [_triage("2602.00001", "accept"), _triage("2602.00002", reasons=("triage_json_error", "x"))],
    )
    # run_month returned normally with zero raised failures, yet a
    # triage_json_error placeholder was persisted for a current candidate.
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: _stats(month))
    assert module.main(["--start", "2026-02", "--end", "2026-02"]) == 0
    assert not (data_dir / "backfill_progress.json").exists()
    assert "placeholder_triage=2602.00002" in capsys.readouterr().out


def test_stale_placeholder_for_non_candidate_does_not_block_completion(backfill, monkeypatch):
    module, data_dir = backfill
    _seed_month(
        data_dir,
        "2026-02",
        ["2602.00001"],
        [_triage("2602.00001", "accept"), _triage("2602.09999", reasons=("automatic_reject_fallback", "x"))],
    )
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: _stats(month))
    assert module.main(["--start", "2026-02", "--end", "2026-02"]) == 0
    saved = json.loads((data_dir / "backfill_progress.json").read_text())
    assert saved["completed_months"] == ["2026-02"]


def test_editorial_override_of_placeholder_is_not_pending(backfill, monkeypatch):
    module, data_dir = backfill
    override = _triage("2602.00002", "accept", reasons=("triage_json_error", "editorial_override: curated"))
    _seed_month(data_dir, "2026-02", ["2602.00002"], [override])
    monkeypatch.setattr(module, "run_month", lambda _cfg, month: _stats(month))
    module.main(["--start", "2026-02", "--end", "2026-02"])
    assert json.loads((data_dir / "backfill_progress.json").read_text())["completed_months"] == ["2026-02"]


def _backfill_workflow():
    return yaml.safe_load(Path(".github/workflows/backfill.yml").read_text())


def test_backfill_step_times_out_before_job_so_commit_still_runs():
    wf = _backfill_workflow()
    job = next(iter(wf["jobs"].values()))
    steps = {s.get("name"): s for s in job["steps"]}
    run_step = next(s for s in job["steps"] if s.get("id") == "pipeline")
    commit_step = next(s for s in job["steps"] if "git commit" in str(s.get("run", "")))
    assert run_step["timeout-minutes"] < job["timeout-minutes"]
    assert "!cancelled()" in str(commit_step.get("if", ""))
    later = job["steps"][job["steps"].index(run_step) + 1 :]
    assert all("!cancelled()" in str(s.get("if", "")) for s in later if "git" in str(s.get("run", ""))), steps.keys()


def test_backfill_budget_default_leaves_headroom_under_step_cap():
    wf = _backfill_workflow()
    on = wf.get("on", wf.get(True))
    budget = float(on["workflow_dispatch"]["inputs"]["time_budget_minutes"]["default"])
    job = next(iter(wf["jobs"].values()))
    run_step = next(s for s in job["steps"] if s.get("id") == "pipeline")
    assert budget < run_step["timeout-minutes"]
    assert f"INPUT_BUDGET:-{int(budget)}" in run_step["run"]


def test_check_json_files_flags_truncated_json(tmp_path):
    spec = importlib.util.spec_from_file_location("check_json_files", Path("scripts/check_json_files.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text('{"a": 1}')
    bad.write_text('{"a": [1, 2')
    assert module.main([str(good), str(tmp_path / "missing.json")]) == 0
    assert module.main([str(good), str(bad)]) == 1
    assert module.main([]) == 0


def test_discarding_docs_also_rolls_back_backfill_progress():
    job = next(iter(_backfill_workflow()["jobs"].values()))
    run = next(s for s in job["steps"] if "git commit" in str(s.get("run", "")))["run"]
    discard = run[run.index("check_json_files.py") : run.index("git add -A docs/")]
    assert "git checkout -- docs/" in discard
    # Months marked complete this run lost their page updates; they must rerun.
    assert "git checkout -- data/backfill_progress.json" in discard
    assert "rm -f data/backfill_progress.json" in discard


def test_backfill_schedule_shares_sqlite_group_and_never_overlaps_itself():
    wf = _backfill_workflow()
    on = wf.get("on", wf.get(True))
    assert wf["concurrency"] == {"group": "digest-sqlite-write", "cancel-in-progress": False}
    job = next(iter(wf["jobs"].values()))
    hours: list[int] = []
    for entry in on["schedule"]:
        minute, hour, dom, month, dow = entry["cron"].split()
        assert (dom, month, dow) == ("*", "*", "*")
        hours.extend(int(h) for h in hour.split(","))
    hours.sort()
    gaps = [(b - a) % 24 or 24 for a, b in zip(hours, hours[1:] + hours[:1])]
    # A run must finish before the next slot, or two backfills could queue and
    # the newer pending one would cancel a pending Daily Digest.
    assert min(gaps) * 60 > job["timeout-minutes"]


def test_scheduled_backfill_falls_back_to_dispatch_defaults():
    wf = _backfill_workflow()
    on = wf.get("on", wf.get(True))
    inputs = on["workflow_dispatch"]["inputs"]
    job = next(iter(wf["jobs"].values()))
    run_step = next(s for s in job["steps"] if s.get("id") == "pipeline")
    commit_step = next(s for s in job["steps"] if "git commit" in str(s.get("run", "")))
    for step in (run_step, commit_step):
        env = step["env"]
        assert env["INPUT_START"] == f"${{{{ inputs.start_month || '{inputs['start_month']['default']}' }}}}"
        assert env["INPUT_END"] == f"${{{{ inputs.end_month || '{inputs['end_month']['default']}' }}}}"
    budget = inputs["time_budget_minutes"]["default"]
    assert run_step["env"]["INPUT_BUDGET"] == f"${{{{ inputs.time_budget_minutes || '{budget}' }}}}"


def test_backfill_paces_parallel_triage_with_shared_token_budget():
    job = next(iter(_backfill_workflow()["jobs"].values()))
    env = next(s for s in job["steps"] if s.get("id") == "pipeline")["env"]
    assert int(env["LLM_TRIAGE_WORKERS"]) > 1
    assert env["LLM_REASONING_EFFORT_TRIAGE"] == "minimal"
    # Free tier is ~16k input tokens/min and 30 RPM; keep headroom.
    assert 0 < int(env["LLM_TPM_LIMIT"]) < 16_000
    assert 0 < int(env["LLM_RPM_LIMIT"]) < 30
    # Fixed sleeps are redundant once the shared limiter paces every call.
    assert float(env["LLM_TRIAGE_SLEEP_SECONDS"]) == 0
    assert float(env["LLM_CALL_SLEEP_SECONDS"]) == 0


def test_backfill_respects_arxiv_pacing_and_outlasts_throttling():
    job = next(iter(_backfill_workflow()["jobs"].values()))
    env = next(s for s in job["steps"] if s.get("id") == "pipeline")["env"]
    # arXiv API terms: no more than one request every three seconds.
    assert float(env["ARXIV_RATE_LIMIT_SECONDS"]) >= 3
    retries = int(env["ARXIV_RETRIES"])
    backoff = float(env["ARXIV_RETRY_BACKOFF_SECONDS"])
    from eegfm_digest.arxiv import ARXIV_MAX_RETRY_SLEEP_SECONDS

    total_wait = sum(min(backoff * 2**i, ARXIV_MAX_RETRY_SLEEP_SECONDS) for i in range(retries))
    assert total_wait >= 10 * 60


def test_backfill_reads_committed_arxiv_snapshots():
    job = next(iter(_backfill_workflow()["jobs"].values()))
    env = next(s for s in job["steps"] if s.get("id") == "pipeline")["env"]
    assert env["ARXIV_CACHE_DIR"] == "data/arxiv_cache"


def test_backfill_push_steps_run_only_after_a_commit():
    job = next(iter(_backfill_workflow()["jobs"].values()))
    commit = next(s for s in job["steps"] if s.get("id") == "commit")
    assert 'committed=false" >> "$GITHUB_OUTPUT"' in commit["run"]
    assert 'committed=true" >> "$GITHUB_OUTPUT"' in commit["run"]
    after = job["steps"][job["steps"].index(commit) + 1 :]
    assert after, "expected token refresh + push steps after commit"
    for step in after:
        cond = str(step.get("if", ""))
        assert "!cancelled()" in cond and "steps.commit.outputs.committed == 'true'" in cond, step


def test_backfill_rejects_mistyped_month(backfill):
    module, _ = backfill
    with pytest.raises(ValueError, match="invalid month"):
        module.main(["--start", "2021-01", "--end", "2026-00"])
