# AGENTS.md
# Instructions for Codex (development-time). Not runtime “agents”.

## Goal
Implement SPEC.md using:
- arXiv API (Atom feed)
- Google AI Studio (primary) or OpenRouter (fallback) chat completions API
- SQLite for state
- deterministic HTML site output in docs/

## Key choices (do not deviate without updating SPEC.md)
- LLM provider: Google AI Studio (gemma-4-31b-it); OpenRouter still supported as fallback
- Publishing: GitHub Pages from /docs (static HTML, no-Jekyll)

## Environment variables
- GEMINI_API_KEY (primary)
- GEMINI_MODEL_TRIAGE (default: gemma-4-31b-it)
- GEMINI_MODEL_SUMMARY (default: gemma-4-31b-it)
- OPENROUTER_API_KEY (optional fallback)
- OPENROUTER_MODEL_TRIAGE
- OPENROUTER_MODEL_SUMMARY
- DAILY_MAX_STRAGGLERS (0 = unlimited; daily workflow sets 8)

## Implementation rules
- Keep pipeline staged: fetch -> triage -> (pdf+extract) -> summarize -> render -> publish.
- PDFs are downloaded ONLY after acceptance/borderline triage.
- All LLM outputs must validate against JSON Schemas in /schemas.
- If JSON invalid: retry once using prompts/repair_json.md; then log error and continue.
- Do not commit PDFs by default (add to .gitignore).

## Commit hygiene
- Prefer small, focused commits before starting a new logical change area when there is already completed work worth preserving.
- Do not mix unrelated staged or unstaged work into the current task's commit.
- When a task naturally splits into phases, commit the finished phase before starting the next one.
- Do not create checkpoint commits for trivial edits unless they materially reduce risk or protect important progress.
- Never amend or rewrite existing commits unless explicitly requested.

## PR workflow
- Prefer working in PR-sized slices: one logical change area per commit/PR whenever practical.
- If a task expands beyond a clean review scope, split it into sequential phases rather than one large all-in diff.
- Keep tests, docs, and config changes in the same PR when they are necessary to understand or validate the code change.
- Before starting the next major slice, leave the repo in a state that could plausibly be opened as a reviewable PR.
- When summarizing work, frame it in PR terms: user-visible outcome, key implementation points, tests run, and notable risks.

## Repo layout to create
- src/eegfm_digest/
  - run.py (CLI)
  - config.py
  - arxiv.py
  - keywords.py
  - db.py
  - llm.py
  - triage.py
  - pdf.py
  - summarize.py
  - render.py
  - site.py (HTML generation helpers)
- prompts/
- schemas/
- docs/
- tests/
- data/
- outputs/

## Commands
- install: pip install -e .
- run (monthly backfill): python -m eegfm_digest.run --month YYYY-MM
- run (incremental daily): python -m eegfm_digest.run --daily
- tests: pytest -q

## Daily mode
- `--daily` resolves `since = last_query_end_utc - overlap_hours` (default 6h) from `data/last_successful_run.json`, or falls back to a 24h lookback when that file is absent.
- `--until` defaults to wall-clock UTC.  `--since` / `--until` override everything (useful for backfills).
- The run log is written when `run_window` returns without raising; per-paper JSON/triage misses are warnings and still advance the log (stragglers retry them). `ArxivFetchError` and `LLMRateLimitError` fail the job so the next run re-covers the window via the 6h overlap.
- Scheduled by `.github/workflows/daily-digest.yml` on a `0 10 * * *` cron; `workflow_dispatch` also exposes `since`/`until`/`dry_run` inputs for manual verification and backfills.
- Commit pattern: outputs+SQLite in one commit (even after a hard pipeline fail), `data/last_successful_run.json` in a second commit only on pipeline success. Never amend the run log into a prior failed-pipeline commit.
- Push uses a GitHub App token minted after the pipeline. The checkout token expires after one hour, which is shorter than a typical daily run.

## Scope
- Brain-FM digest: EEG, MEG, iEEG, spikes/calcium, fMRI, fNIRS (`modalities` on each triage row).
- Changing `prompts/triage.md` or `schemas/triage.json` invalidates every cached triage row; re-run history with the Backfill workflow. It resumes on a twice-daily cron until `data/backfill_progress.json` covers the default range; delete that schedule afterwards. Before it, snapshot arXiv candidates locally with `python scripts/prefetch_arxiv.py --start 2021-01 --end 2026-11` and commit `data/arxiv_cache/` (re-run after changing `keywords.py`).
- Changing `prompts/summarize.md` invalidates summaries unless the old hash is added to `COMPATIBLE_SUMMARY_PROMPT_HASHES` (only when old summaries stay valid).
- Triage accuracy check: `python -m eegfm_digest.eval_triage score --gold tests/fixtures/triage_eval_gold_v2_brainfm.jsonl`.

## Publishing
- docs/.nojekyll must live inside docs/ (not repo root).
- docs/index.html should be updated on each run to link to the newest month.
