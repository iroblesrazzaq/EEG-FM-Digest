# SPEC.md

## 1) Overview
Implement an incremental “Brain Foundation Model Digest” pipeline (originally EEG-only; since Dec 2026 it covers EEG, MEG, iEEG, spikes/calcium, fMRI, and fNIRS).  Historically the pipeline was run once per month; the canonical production mode is now a daily incremental run that re-triages only papers submitted since the last successful run.  The site is still organized one page per month.

Current provider plan:
- GitHub-hosted scheduled and manual runs use Google AI Studio with `gemma-4-31b-it`
- OpenRouter remains a supported fallback/provider option for local or batch runs

### Pipeline stages
- **Stage 1 (Retrieve):** Query arXiv with one high-recall **title+abstract keyword query per modality group**, unioned.
- **Stage 2 (Triage):** A configured **Google AI Studio or OpenRouter model** reviews title+abstract and decides whether it is a **Brain-FM** paper and which recording **modalities** it covers (strict JSON output).
- **Stage 3 (Deep summary):** Download PDF for accepted papers, extract text, and use a stronger configured **Google AI Studio or OpenRouter model** to generate a **deep structured summary** (strict JSON output).
- **Stage 4 (Publish):** Generate a static GitHub Pages site in `docs/` with **one subpage per month** containing paper cards.

### Outputs (per month `YYYY-MM`)
Pipeline artifacts:
- `outputs/YYYY-MM/arxiv_raw.json` — raw candidates from Stage 1
- `outputs/YYYY-MM/triage.jsonl` — one triage decision per candidate
- `outputs/YYYY-MM/papers.jsonl` — one deep summary per accepted paper
- `outputs/YYYY-MM/backend_rows.jsonl` — canonical backend artifact (one merged row per candidate)
- `outputs/YYYY-MM/digest.json` — structured digest index (sections + top picks)
- `data/digest.sqlite` — persistent state for incremental runs

Public site artifacts (GitHub Pages):
- `docs/index.html` — home (latest + archive)
- `docs/digest/YYYY-MM/index.html` — monthly page with paper cards
- `docs/digest/YYYY-MM/papers.json` — monthly structured data (for debugging + future UI)
- `docs/assets/style.css`
- `docs/assets/site.js` (search/filter and the per-modality views)
- `docs/<modality>/index.html` — short entry URL per modality (`eeg`, `meg`, `ieeg`, `spikes`, `fmri`, `fnirs`) redirecting to `index.html?modality=<code>`
- `docs/data/months.json` — month manifest; each row carries `modality_counts` and the featured paper's `modalities`
- `docs/.nojekyll`

## 2) Definitions

### 2.1 What counts as a Brain Foundation Model paper (Brain-FM)
A paper is Brain-FM if:
- Recordings of brain activity in an in-scope modality are a **primary** data source: `eeg`, `meg`, `ieeg` (iEEG/ECoG/sEEG), `spikes` (single/multi-unit, LFP, Neuropixels, intracortical, calcium imaging; human or animal), `fmri`, `fnirs`,
AND
- The work centers on a **general-purpose pretrained representation/model** intended to transfer/generalize across tasks, datasets, subjects, animals, or recording setups, often via SSL/pretraining, large-scale training, or “foundation model” framing.

Also in scope (ecosystem): benchmarks, adaptation/post-training, applying non-brain FMs (time-series FMs, LLMs, vision/audio) to brain data when framed as FM transfer, scaling/interpretability analyses, pretraining corpora/infrastructure, surveys/roadmaps.

Include borderline papers if plausibly relevant but unclear from abstract (`decision="borderline"`).

Exclude:
- purely supervised single-task models with no pretraining/transfer/generalization framing
- structural imaging only (sMRI, DTI, CT, PET); spiking neural networks without recorded neural data; non-brain biosignals only
- LLM/vision-to-brain encoding/alignment analyses that do not pretrain a reusable brain-data model

The full operational definition is `prompts/triage.md`.

## 3) Stage 1: arXiv candidate retrieval

### 3.1 Category filter
None.  Retrieval is keyword-only; Stage 2 LLM triage is the precision gate.

### 3.2 Keyword strategy (title+abstract)
Source of truth: `src/eegfm_digest/keywords.py`.  One query per modality group
(`eeg`, `meg`, `ieeg`, `spikes`, `fmri`, `fnirs`, `general`), each:

- `(modality terms, OR) AND (FM terms, OR)`

FM terms = explicit framing (`"foundation model(s)"`, `pretrain`, `"pre-trained"`, `"pre-training"`, `"self-supervised"`, `"masked autoencoder"`, `"large-scale"`, `generalist`, `"scaling law(s)"`) + broad recall terms (`transfer`, `generalization`, `generalizable`, `"representation learning"`, `masked`, `contrastive`).

arXiv API constraints (measured; keep these when editing terms):
- every term gets its own `all:` prefix — `all:(a OR b)` grouping drops matches
- no wildcards — they are not stemmed (`generaliz*` matched 3 papers where `generalization` matched 42); plain words are stemmed (`pretrain` covers pretrained/pretraining)
- hyphenated words are phrases and must be listed explicitly (`"pre-trained"`)
- a single merged query times out at page size 100, hence one query per group
- ambiguous anchors were removed after sampling (e.g. `two-photon`, `electrophysiology`, `near-infrared spectroscopy`, bare `intracranial`, `neuroimaging`)

### 3.3 arXiv query implementation
- Use arXiv API endpoint `https://export.arxiv.org/api/query`
- Each group query gets `AND submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]` for the run window (month mode uses the month bounds).
- Parameters: `search_query`, `start`, `max_results`, `sortBy=submittedDate`, `sortOrder=descending`
- Paginate until fewer than `max_results` returned or `start` exceeds a configured cap.
- Union + dedupe across groups; each candidate records `query_groups` (which groups matched).

### 3.4 Time window
For run month `YYYY-MM`, include papers with `published` in:
- `[start_of_month, start_of_next_month)`

Use `published` for inclusion, not `updated`.

### 3.5 Dedupe/versioning
- `arxiv_id_base`: strip version suffix `vN` if present.
- Keep latest version metadata (largest vN) but store under base key.

### 3.6 Rate limiting
- Sleep at least `ARXIV_RATE_LIMIT_SECONDS` (default 2) between paginated API calls.

## 4) Stage 2: Cheap LLM triage on abstract

### 4.1 Inputs to triage model
Provide:
- title
- abstract

### 4.2 Output schema: `TriageDecision`
Write JSON only, validate with `schemas/triage.json`.

Model output keys:
- `decision` in `["accept", "reject", "borderline"]`
- `confidence` in `[0,1]`
- `reasons` (2-4 short evidence-based strings)
- `modalities` (0-4 of `eeg|meg|ieeg|spikes|fmri|fnirs`; drives the site's per-modality views). Rows written before the Brain-FM scope have no `modalities` and are treated as `["eeg"]`.

Persistence rule:
- pipeline deterministically attaches `arxiv_id_base` outside model output.

Decision logic:
- trust model `decision` as returned (no local decision rewrite policy).

### 4.3 JSON repair
If parse/schema fails:
- retry once with `prompts/repair_json.md`
- if still failing: store error, mark reject with `confidence=0.0` and reason `triage_json_error`
- placeholder rows (`triage_json_error`, `triage_exception:*`, `automatic_reject_fallback`) are never served from cache; the next run retries them. Rows with an `editorial_override:*` reason stay cached across prompt changes.

## 5) Stage 3: Deep summary (PDF + extraction + strong LLM model)

### 5.1 Which papers proceed
Proceed for:
- accept
- borderline optionally (cap with `MAX_BORDERLINE_PDFS`)

### 5.2 PDF download
- Save to: `outputs/YYYY-MM/pdfs/{arxiv_id_base}.pdf`
- Rate limit: `PDF_RATE_LIMIT_SECONDS` default 5
- Cache: skip if exists
- Send an identifying `User-Agent`. If a versioned arXiv PDF URL fails, retry once with `https://arxiv.org/pdf/{arxiv_id_base}`.
- If the PDF is missing, download/extract fails, or extracted text is empty: still summarize from the arXiv abstract (title+abstract already in metadata). Set `used_fulltext=false` and record the PDF error plus `abstract_only_fallback` in `notes`. Do not treat this as a summary failure.
- Later runs retry the PDF for abstract-only summaries. If extract then succeeds, replace with a full-text summary. If it still fails, keep the cached abstract summary (no extra LLM call).
- Space every PDF HTTP attempt (success or failure) by `PDF_RATE_LIMIT_SECONDS`.
- `--no-pdf` remains a hard skip (no summary attempt).

### 5.3 Text extraction
- Extract to: `outputs/YYYY-MM/text/{arxiv_id_base}.txt`
- Preferred: `pymupdf`
- Fallback chain: `pypdf`, then `pdfminer.six`
- Save extraction metadata: pages, chars, tool, errors

### 5.4 Deep summary input strategy
Summary input always includes:
- `arxiv_id_base`, `title`, `published_date`, `categories`, `abstract`, and triage decision fields.

For extracted paper text:
- Prefer full extracted `fulltext` if token count is within `SUMMARY_MAX_INPUT_TOKENS`.
- If fulltext is too large (or token count fails), send deterministic `fulltext_slices` with fixed keys:
  - `abstract`, `introduction`, `methods`, `results`, `conclusion`, `excerpt`.
- Missing slices are empty strings; `excerpt` is always populated as fallback.
- If no PDF text is available, send the arXiv abstract as `fulltext_slices.abstract` / `excerpt` with `used_fulltext=false`.

### 5.5 Output schema: `PaperSummary`
Validate with `schemas/summary.json`.
Rules:
- no hallucinations; if absent, set null/unknown
- concise, digest-oriented

### 5.6 JSON repair
Same as triage.

## 6) Digest + Site rendering (deterministic)

### 6.1 Digest JSON
Write `outputs/YYYY-MM/digest.json` including:
- stats (candidates, accepted, summarized)
- `featured_paper` nullable arXiv id; defaults to `null` unless explicitly set via CLI
- `top_picks` ids
- sections mapping

### 6.2 Site pages
Generate:
- `docs/digest/YYYY-MM/index.html` with paper cards grouped by paper_type + top picks
- `docs/digest/YYYY-MM/papers.json` containing all PaperSummary objects for that month
- update `docs/index.html` archive (link list) and latest pointer

Site constraints:
- Static HTML must include all content (no JS required to see cards).
- JS (optional) may add search/filter UI but must not be required.

## 7) Persistence (SQLite)
Tables:
- `papers` (candidate metadata)
- `triage` (per arxiv_id_base)
- `summaries` (per arxiv_id_base)
- `runs` (per month)

Incremental:
- skip already-triaged and already-summarized unless `--force`

## 8) CLI
Monthly backfill / single-month run:
`python -m eegfm_digest.run --month YYYY-MM [--feature-paper ARXIV_ID] [--max-candidates N] [--max-accepted N] [--include-borderline] [--no-pdf] [--no-site] [--force]`

Daily incremental run:
`python -m eegfm_digest.run --daily [--since ISO8601] [--until ISO8601] [--overlap-hours H] [--dry-run] [--max-candidates N] [--max-accepted N] [--include-borderline] [--no-pdf] [--no-site] [--force]`

`--feature-paper`:
- optional explicit featured paper id for that month
- defaults to null when omitted
- monthly `run` sets the featured paper only via this flag; GitHub Actions must not auto-select one
- batch backfill reads `configs/featured_papers.json` (map of `YYYY-MM` to arXiv id base or `null`; override path via `featured_papers_path` in the batch config JSON)
- not supported in `--daily` mode

Batch backfill:
- `python -m eegfm_digest.batch --config path/to/config.json` — restores `featured_paper` into each month digest from `configs/featured_papers.json` so full regenerates do not wipe manual picks

`--no-site` mode:
- still writes all `outputs/YYYY-MM/*` artifacts and updates SQLite.
- skips all `docs/` writes.

Defaults:
- month: previous calendar month
- include-borderline: false
- max-candidates: 500
- max-accepted: 80
- overlap-hours: 6 (daily mode)

## 8a) Daily mode semantics

State file: `data/last_successful_run.json` (git-tracked, version 1).
```json
{
  "last_success_utc": "2026-04-22T14:37:00Z",
  "last_query_end_utc": "2026-04-22T14:37:00Z",
  "papers_fetched": 12,
  "papers_accepted": 3,
  "affected_months": ["2026-04"],
  "run_id": "2026-04-22T14:37:00Z",
  "version": 1
}
```

Window resolution:
- `until = --until` or wall-clock UTC.
- `since = --since`, else `last_query_end_utc - overlap_hours` from the run log, else `until - 24h` (first-ever run, with a warning).
- arXiv query: `QUERY` appended with `AND submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]`.
- Window results are grouped by `published[:7]`; each distinct month triggers a normal `run_month` invocation.  SQLite cache ensures already-triaged papers do not re-invoke the LLM.

Success definition: the run is "successful" iff `run_window` returns without raising `ArxivFetchError` or `LLMRateLimitError`.  On success the run log is overwritten with the new window end.  On failure the run log is left untouched and the next run auto-covers the same window via the overlap.  Per-paper invalid JSON is retried once then logged; the run still succeeds and failed papers remain in SQLite for straggler retry.

Never catch `ArxivFetchError` or `LLMRateLimitError` inside `run_window`/`run_month`; daily callers depend on propagation to make the "no run-log advance" decision.

## 9) Configuration (LLM providers)
Env vars:
- `LLM_PROVIDER` (`google` or `openrouter`; default inferred from available API keys)
- `GEMINI_API_KEY`
- `GEMINI_MODEL_TRIAGE`
- `GEMINI_MODEL_SUMMARY`
- `OPENROUTER_API_KEY`
- `OPENROUTER_MODEL_TRIAGE`
- `OPENROUTER_MODEL_SUMMARY`
- `ARXIV_RATE_LIMIT_SECONDS`
- `PDF_RATE_LIMIT_SECONDS`
- `OUTPUT_DIR`
- `DATA_DIR`

Optional:
- `GOOGLE_API_KEY` (alias for `GEMINI_API_KEY`)
- `LLM_TEMPERATURE_TRIAGE` default 0.2
- `LLM_TEMPERATURE_SUMMARY` default 0.2
- `LLM_MAX_OUTPUT_TOKENS_TRIAGE` default 1024
- `LLM_MAX_OUTPUT_TOKENS_SUMMARY` default 2048
- `SUMMARY_MAX_INPUT_TOKENS` default 120000
- `DAILY_MAX_STRAGGLERS` default 0 (unlimited). Daily workflow sets 8 so leftover JSON failures drain across days instead of one 429 storm.

## 10) Testing
- Unit tests: arXiv parsing, month boundaries, dedupe, schema validation, render snapshots
- Fixture-based integration test: cached `arxiv_raw.json`, stubbed LLM outputs

## 11) GitHub Actions
- `.github/workflows/daily-digest.yml`: production incremental workflow. Runs on a `0 10 * * *` cron and also supports `workflow_dispatch` for verification runs and backfills. It runs `python -m eegfm_digest.run --daily`, then commits outputs + `data/digest.sqlite` even if the pipeline hard-failed (429 / arXiv), and commits `data/last_successful_run.json` only on pipeline success so a run-log advance is never orphaned from the data it describes. Push mints a new GitHub App installation token. The checkout token expires after one hour, and the daily pipeline regularly runs longer than that.
- Workflows must never auto-select a `featured_paper`. Month rebuilds resolve it from the explicit `--feature-paper` flag, else the curated `configs/featured_papers.json`, else the previous local `digest.json`; a fallback id that is not an accepted paper is dropped with a warning.
- `.github/workflows/backfill.yml`: `workflow_dispatch` with `start_month`/`end_month`; runs `scripts/backfill_months.py`, which calls `run_month` newest-first under a time budget, records finished months in `data/backfill_progress.json` (keyed by triage cache version), and commits partial progress. Re-dispatch to resume; a twice-daily schedule also resumes the default range until it is complete. Backfill triage runs `LLM_TRIAGE_WORKERS` parallel calls with Gemma thinking off (`LLM_REASONING_EFFORT_TRIAGE=minimal`), paced by a shared `LLM_TPM_LIMIT`/`LLM_RPM_LIMIT` budget. Because arXiv intermittently 429s every request from CI, the Backfill workflow reads per-month candidate snapshots from `data/arxiv_cache/` (`ARXIV_CACHE_DIR`), written by `scripts/prefetch_arxiv.py` on a machine arXiv answers; a month without a snapshot matching the current query fingerprint falls back to a live fetch.
- `awesome-sync.yml` only syncs `new_model` papers whose modalities include `eeg`.
- Test workflow: runs pytest on push/PR.
- Manual / ad-hoc single-month runs use the CLI locally with `--month` (no scheduled workflow).
