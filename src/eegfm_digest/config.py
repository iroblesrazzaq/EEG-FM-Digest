from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from typing import Literal

from .llm import LLMCallConfig, infer_provider_from_env, normalize_provider, provider_base_url

DEFAULT_LLM_MODEL = "gemma-4-31b-it"


@dataclass(frozen=True)
class Config:
    llm_model_triage: str
    llm_model_summary: str
    llm_provider: str = "google"
    arxiv_rate_limit_seconds: float = 2.0
    arxiv_connect_timeout_seconds: float = 10.0
    arxiv_read_timeout_seconds: float = 60.0
    arxiv_retries: int = 2
    arxiv_retry_backoff_seconds: float = 2.0
    pdf_rate_limit_seconds: float = 5.0
    output_dir: Path = Path("outputs")
    data_dir: Path = Path("data")
    docs_dir: Path = Path("docs")
    featured_papers_path: Path = Path("configs/featured_papers.json")
    # Read per-month arXiv snapshots from here instead of calling arXiv
    # (scripts/prefetch_arxiv.py writes them). None = always fetch live.
    arxiv_cache_dir: Path | None = None
    max_candidates: int = 1000
    max_accepted: int = 80
    include_borderline: bool = False
    max_borderline_pdfs: int = 20
    text_head_chars: int = 80_000
    text_tail_chars: int = 20_000
    summary_excerpt_chars: int = 18_000
    summary_max_input_tokens: int = 120_000
    llm_call_sleep_seconds: float = 0.0
    llm_triage_sleep_seconds: float = 0.0
    llm_temperature_triage: float = 0.2
    llm_temperature_summary: float = 0.2
    llm_max_output_tokens_triage: int = 1024
    llm_max_output_tokens_summary: int = 2048
    # Parallel triage calls per month (DB writes stay on the main thread).
    llm_triage_workers: int = 1
    # OpenAI-compatible `reasoning_effort` per stage; "" = provider default.
    llm_reasoning_effort_triage: str = ""
    llm_reasoning_effort_summary: str = ""
    llm_timeout_seconds: float = 300.0
    daily_max_stragglers: int = 0


def load_config() -> Config:
    return Config(
        llm_provider=infer_provider_from_env(),
        llm_model_triage=(
            os.environ.get("OPENROUTER_MODEL_TRIAGE")
            or os.environ.get("LLM_MODEL_TRIAGE")
            or os.environ.get("GEMINI_MODEL_TRIAGE")
            or DEFAULT_LLM_MODEL
        ),
        llm_model_summary=(
            os.environ.get("OPENROUTER_MODEL_SUMMARY")
            or os.environ.get("LLM_MODEL_SUMMARY")
            or os.environ.get("GEMINI_MODEL_SUMMARY")
            or DEFAULT_LLM_MODEL
        ),
        arxiv_rate_limit_seconds=float(os.environ.get("ARXIV_RATE_LIMIT_SECONDS", "2")),
        arxiv_connect_timeout_seconds=float(os.environ.get("ARXIV_CONNECT_TIMEOUT_SECONDS", "10")),
        arxiv_read_timeout_seconds=float(os.environ.get("ARXIV_READ_TIMEOUT_SECONDS", "60")),
        arxiv_retries=int(os.environ.get("ARXIV_RETRIES", "2")),
        arxiv_retry_backoff_seconds=float(os.environ.get("ARXIV_RETRY_BACKOFF_SECONDS", "2")),
        pdf_rate_limit_seconds=float(os.environ.get("PDF_RATE_LIMIT_SECONDS", "5")),
        output_dir=Path(os.environ.get("OUTPUT_DIR", "outputs")),
        data_dir=Path(os.environ.get("DATA_DIR", "data")),
        docs_dir=Path(os.environ.get("DOCS_DIR", "docs")),
        featured_papers_path=Path(os.environ.get("FEATURED_PAPERS_PATH", "configs/featured_papers.json")),
        arxiv_cache_dir=Path(os.environ["ARXIV_CACHE_DIR"]) if os.environ.get("ARXIV_CACHE_DIR", "").strip() else None,
        max_candidates=int(os.environ.get("MAX_CANDIDATES", "1000")),
        max_accepted=int(os.environ.get("MAX_ACCEPTED", "80")),
        include_borderline=os.environ.get("INCLUDE_BORDERLINE", "false").lower() in {"1", "true", "yes"},
        max_borderline_pdfs=int(os.environ.get("MAX_BORDERLINE_PDFS", "20")),
        text_head_chars=int(os.environ.get("TEXT_HEAD_CHARS", "80000")),
        text_tail_chars=int(os.environ.get("TEXT_TAIL_CHARS", "20000")),
        summary_excerpt_chars=int(os.environ.get("SUMMARY_EXCERPT_CHARS", "18000")),
        summary_max_input_tokens=int(os.environ.get("SUMMARY_MAX_INPUT_TOKENS", "120000")),
        llm_call_sleep_seconds=float(os.environ.get("LLM_CALL_SLEEP_SECONDS", "0")),
        llm_triage_sleep_seconds=float(os.environ.get("LLM_TRIAGE_SLEEP_SECONDS", "0")),
        llm_temperature_triage=float(os.environ.get("LLM_TEMPERATURE_TRIAGE", "0.2")),
        llm_temperature_summary=float(os.environ.get("LLM_TEMPERATURE_SUMMARY", "0.2")),
        llm_max_output_tokens_triage=int(os.environ.get("LLM_MAX_OUTPUT_TOKENS_TRIAGE", "1024")),
        llm_max_output_tokens_summary=int(os.environ.get("LLM_MAX_OUTPUT_TOKENS_SUMMARY", "2048")),
        llm_triage_workers=max(1, int(os.environ.get("LLM_TRIAGE_WORKERS", "1"))),
        llm_reasoning_effort_triage=os.environ.get("LLM_REASONING_EFFORT_TRIAGE", "").strip(),
        llm_reasoning_effort_summary=os.environ.get("LLM_REASONING_EFFORT_SUMMARY", "").strip(),
        llm_timeout_seconds=float(os.environ.get("LLM_TIMEOUT_SECONDS", "300")),
        daily_max_stragglers=max(0, int(os.environ.get("DAILY_MAX_STRAGGLERS", "0"))),
    )


def stage_llm_config(
    cfg: Config,
    stage: Literal["triage", "summary"],
    *,
    api_key: str,
    provider: str | None = None,
    model: str | None = None,
) -> LLMCallConfig:
    """Build a stage's LLMCallConfig from ``cfg``.

    Every entrypoint (pipeline, batch, backfill, scripts) goes through this
    so per-stage knobs such as reasoning effort and timeout cannot be
    silently dropped by one caller.  ``provider``/``model`` override cfg
    (batch configs choose them per run).
    """
    resolved_provider = normalize_provider(provider or cfg.llm_provider)
    if stage == "triage":
        default_model = cfg.llm_model_triage
        temperature = cfg.llm_temperature_triage
        max_output_tokens = cfg.llm_max_output_tokens_triage
        reasoning_effort = cfg.llm_reasoning_effort_triage
    elif stage == "summary":
        default_model = cfg.llm_model_summary
        temperature = cfg.llm_temperature_summary
        max_output_tokens = cfg.llm_max_output_tokens_summary
        reasoning_effort = cfg.llm_reasoning_effort_summary
    else:
        raise ValueError(f"unknown LLM stage: {stage!r}")
    return LLMCallConfig(
        provider=resolved_provider,
        api_key=api_key,
        model=model or default_model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        base_url=provider_base_url(resolved_provider),
        reasoning_effort=reasoning_effort or None,
        timeout_seconds=cfg.llm_timeout_seconds,
    )
