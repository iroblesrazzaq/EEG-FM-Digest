from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GOOGLE_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GOOGLE_PROVIDER_ALIASES = {"google", "google_ai_studio", "gemini"}
OPENAI_COMPAT_PROVIDER_ALIASES = {"openai", "openrouter"} | GOOGLE_PROVIDER_ALIASES
DEFAULT_RATE_LIMIT_RETRIES = 5
DEFAULT_RATE_LIMIT_BACKOFF_SECONDS = 5.0
DEFAULT_RATE_LIMIT_MAX_SLEEP_SECONDS = 120.0
DEFAULT_TRANSIENT_RETRIES = 3
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_TRANSIENT_BACKOFF_SECONDS = 2.0
TRANSIENT_HTTP_STATUSES = frozenset(range(500, 600))
_RETRY_IN_RE = re.compile(r"retry in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(
    r"['\"]retryDelay['\"]\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s['\"]", re.IGNORECASE
)


@dataclass(frozen=True)
class LLMCallConfig:
    provider: str
    api_key: str
    model: str
    temperature: float
    max_output_tokens: int
    base_url: str | None = None
    # Sent as OpenAI-compatible `reasoning_effort` when set. On Google AI
    # Studio this maps to the Gemma/Gemini thinking level ("minimal" turns
    # thinking off for gemma-4-31b-it). Not part of any cache descriptor.
    reasoning_effort: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    provider: str
    model: str
    raw: Any | None = None


class LLMCaller(Protocol):
    def call(self, prompt: str, schema: dict[str, Any] | None = None) -> LLMCallResult: ...

    def count_tokens(self, content: str) -> int: ...

    def close(self) -> None: ...


class LLMRateLimitError(RuntimeError):
    pass


def _exception_body_text(exc: Exception) -> str:
    """Return the fullest available error body for retry parsing."""
    response = getattr(exc, "response", None)
    if response is not None:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text
        try:
            payload = response.json()
        except Exception:
            payload = None
        if payload is not None:
            return json.dumps(payload, ensure_ascii=False)
    body = getattr(exc, "body", None)
    if body is not None:
        if isinstance(body, str):
            return body
        try:
            return json.dumps(body, ensure_ascii=False)
        except Exception:
            return str(body)
    return str(exc)


def parse_retry_after_seconds(detail: str) -> float | None:
    """Extract provider-suggested wait time from a 429 body (Gemini RetryInfo)."""
    if not detail:
        return None
    match = _RETRY_IN_RE.search(detail) or _RETRY_DELAY_RE.search(detail)
    if not match:
        return None
    try:
        seconds = float(match.group(1))
    except ValueError:
        return None
    if seconds < 0:
        return None
    return seconds


def rate_limit_sleep_seconds(
    detail: str,
    *,
    attempt: int,
    floor_backoff_seconds: float,
    max_sleep_seconds: float = DEFAULT_RATE_LIMIT_MAX_SLEEP_SECONDS,
) -> float:
    """Prefer provider RetryInfo; otherwise exponential backoff from floor."""
    parsed = parse_retry_after_seconds(detail)
    if parsed is not None:
        sleep_for = parsed
    else:
        sleep_for = floor_backoff_seconds * (2**attempt)
    return min(max(sleep_for, 0.0), max_sleep_seconds)


class TokenRateLimiter:
    """Thread-safe sliding-window limiter for tokens/requests per minute.

    Every LLM call (triage, repair, summary) acquires its estimated input
    tokens before it is sent, so concurrent workers share one free-tier
    budget instead of each sleeping a fixed interval.  ``pause`` blocks all
    callers after a 429 so parallel workers back off together.
    """

    WINDOW_SECONDS = 60.0

    def __init__(
        self,
        tokens_per_minute: int = 0,
        requests_per_minute: int = 0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.tokens_per_minute = max(0, int(tokens_per_minute))
        self.requests_per_minute = max(0, int(requests_per_minute))
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._events: deque[tuple[float, int]] = deque()
        self._blocked_until = 0.0

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + max(0.0, seconds))

    def acquire(self, tokens: int) -> float:
        """Block until ``tokens`` fit in the window; return seconds waited."""
        if self.tokens_per_minute:
            tokens = min(max(0, int(tokens)), self.tokens_per_minute)
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._events and now - self._events[0][0] >= self.WINDOW_SECONDS:
                    self._events.popleft()
                if now < self._blocked_until:
                    wait = self._blocked_until - now
                else:
                    used = sum(t for _, t in self._events)
                    over_tpm = bool(self.tokens_per_minute) and used + tokens > self.tokens_per_minute
                    over_rpm = (
                        bool(self.requests_per_minute) and len(self._events) >= self.requests_per_minute
                    )
                    if not (over_tpm or over_rpm):
                        self._events.append((now, tokens))
                        return waited
                    wait = self.WINDOW_SECONDS - (now - self._events[0][0])
            wait = max(wait, 0.05)
            self._sleep(wait)
            waited += wait


_SHARED_LIMITERS: dict[tuple[str, str], TokenRateLimiter] = {}
_SHARED_LIMITERS_LOCK = threading.Lock()


def shared_rate_limiter(provider: str, model: str) -> TokenRateLimiter | None:
    """One limiter per (provider, model) from LLM_TPM_LIMIT / LLM_RPM_LIMIT.

    Free-tier quotas are per project and model, so triage and summary
    callers for the same model share it.  Returns None when both are unset/0.
    """
    tpm = int(os.environ.get("LLM_TPM_LIMIT", "0") or 0)
    rpm = int(os.environ.get("LLM_RPM_LIMIT", "0") or 0)
    if tpm <= 0 and rpm <= 0:
        return None
    key = (normalize_provider(provider), model)
    with _SHARED_LIMITERS_LOCK:
        limiter = _SHARED_LIMITERS.get(key)
        if (
            limiter is None
            or limiter.tokens_per_minute != max(0, tpm)
            or limiter.requests_per_minute != max(0, rpm)
        ):
            limiter = TokenRateLimiter(tpm, rpm)
            _SHARED_LIMITERS[key] = limiter
        return limiter


def _usage_fields(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    out: dict[str, int] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, int):
            out[name] = value
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    if isinstance(reasoning, int):
        out["reasoning_tokens"] = reasoning
    return out


def _is_reasoning_param_rejection(status_code: Any, detail: str) -> bool:
    if status_code != 400:
        return False
    lowered = detail.lower()
    return "reasoning" in lowered or "thinking" in lowered


def normalize_provider(provider: str) -> str:
    normalized = provider.strip().lower().replace("-", "_")
    if normalized in GOOGLE_PROVIDER_ALIASES:
        return "google"
    return normalized


def infer_provider_from_env(default: str = "google") -> str:
    explicit = os.environ.get("LLM_PROVIDER") or os.environ.get("LLM_API_PROVIDER")
    if explicit:
        return normalize_provider(explicit)
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "google"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return normalize_provider(default)


def provider_base_url(provider: str) -> str | None:
    normalized = normalize_provider(provider)
    if normalized == "openrouter":
        return OPENROUTER_BASE_URL
    if normalized == "google":
        return GOOGLE_OPENAI_BASE_URL
    return None


def provider_supports_json_object(provider: str) -> bool:
    return normalize_provider(provider) in {"openai", "openrouter"}


class OpenAICall:
    """OpenAI-compatible chat-completions wrapper.

    This is used with OpenRouter and Google AI Studio by setting `base_url`.
    """

    def __init__(self, config: LLMCallConfig):
        normalized_provider = normalize_provider(config.provider)
        self.config = replace(
            config,
            provider=normalized_provider,
            base_url=config.base_url or provider_base_url(normalized_provider),
        )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Missing `openai` package. Install project dependencies first.") from exc

        # max_retries=0: the SDK would otherwise retry 429/5xx twice on its
        # own, silently, before `call` sees (and logs) anything.  `call` owns
        # all retry/backoff so every wait shows up in the job log.  The SDK
        # default timeout (600s) also let one stuck request stall a worker
        # for ten minutes.
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            max_retries=0,
            timeout=self.config.timeout_seconds,
        )
        self._limiter = shared_rate_limiter(self.config.provider, self.config.model)
        self._reasoning_rejected = False

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    def count_tokens(self, content: str) -> int:
        # Approximate token count for routing fulltext vs slices.
        return max(1, len(content) // 4)

    def _extract_text_from_part(self, part: Any) -> str:
        if isinstance(part, str):
            return part
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                return text
            if isinstance(text, dict):
                nested = text.get("value")
                if isinstance(nested, str):
                    return nested
            if isinstance(part.get("content"), str):
                return str(part["content"])
            return ""
        text = getattr(part, "text", None)
        if isinstance(text, str):
            return text
        if isinstance(text, dict):
            nested = text.get("value")
            if isinstance(nested, str):
                return nested
        content = getattr(part, "content", None)
        if isinstance(content, str):
            return content
        return ""

    def _extract_text_from_dump(self, payload: dict[str, Any]) -> str:
        choices = payload.get("choices", [])
        if not isinstance(choices, list) or not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [self._extract_text_from_part(item) for item in content]
            return "".join(part for part in parts if part).strip()
        return ""

    def _extract_text(self, response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            model_dump = getattr(response, "model_dump", None)
            if callable(model_dump):
                return self._extract_text_from_dump(model_dump())
            return ""
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                text = self._extract_text_from_part(item)
                if text:
                    parts.append(str(text))
            return "".join(parts).strip()
        model_dump = getattr(response, "model_dump", None)
        if callable(model_dump):
            return self._extract_text_from_dump(model_dump())
        return ""

    def call(self, prompt: str, schema: dict[str, Any] | None = None) -> LLMCallResult:
        req: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
        }
        if schema is not None and provider_supports_json_object(self.config.provider):
            req["response_format"] = {"type": "json_object"}
        if self.config.reasoning_effort and not getattr(self, "_reasoning_rejected", False):
            req["reasoning_effort"] = self.config.reasoning_effort
        limiter: TokenRateLimiter | None = getattr(self, "_limiter", None)
        estimated_tokens = self.count_tokens(prompt)

        rate_backoff = float(
            os.environ.get("LLM_RATE_LIMIT_BACKOFF_SECONDS", str(DEFAULT_RATE_LIMIT_BACKOFF_SECONDS))
        )
        rate_retries = int(os.environ.get("LLM_RATE_LIMIT_RETRIES", str(DEFAULT_RATE_LIMIT_RETRIES)))
        max_sleep_seconds = float(
            os.environ.get("LLM_RATE_LIMIT_MAX_SLEEP_SECONDS", str(DEFAULT_RATE_LIMIT_MAX_SLEEP_SECONDS))
        )
        transient_backoff = float(
            os.environ.get("LLM_TRANSIENT_BACKOFF_SECONDS", str(DEFAULT_TRANSIENT_BACKOFF_SECONDS))
        )
        transient_retries = int(
            os.environ.get("LLM_TRANSIENT_RETRIES", str(DEFAULT_TRANSIENT_RETRIES))
        )
        started = time.monotonic()
        waited_for_limiter = 0.0
        attempt = 0
        while True:
            if limiter is not None:
                waited_for_limiter += limiter.acquire(estimated_tokens)
            try:
                response = self._client.chat.completions.create(**req)
                break
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                response = getattr(exc, "response", None)
                if status_code is None and response is not None:
                    status_code = getattr(response, "status_code", None)
                if "reasoning_effort" in req and _is_reasoning_param_rejection(
                    status_code, _exception_body_text(exc)
                ):
                    # Model does not accept this thinking level; fall back to
                    # the provider default once and stop sending it.
                    print(
                        f"[llm] WARNING: reasoning_effort={req['reasoning_effort']!r} rejected "
                        f"by model={self.config.model}; retrying without it",
                        flush=True,
                    )
                    req.pop("reasoning_effort")
                    self._reasoning_rejected = True
                    continue
                if status_code in {402, 429}:
                    full_detail = _exception_body_text(exc)
                    detail = full_detail[:500]
                    if attempt < rate_retries:
                        sleep_for = rate_limit_sleep_seconds(
                            full_detail,
                            attempt=attempt,
                            floor_backoff_seconds=rate_backoff,
                            max_sleep_seconds=max_sleep_seconds,
                        )
                        print(
                            f"[llm] rate_limit status={status_code} attempt={attempt + 1}/"
                            f"{rate_retries + 1} sleep={sleep_for:.1f}s model={self.config.model}",
                            flush=True,
                        )
                        if limiter is not None:
                            limiter.pause(sleep_for)
                        time.sleep(sleep_for)
                        attempt += 1
                        continue
                    raise LLMRateLimitError(
                        f"openai_compat_rate_limit_or_quota status={status_code} body={detail}"
                    ) from exc
                transient = status_code in TRANSIENT_HTTP_STATUSES or (
                    status_code is None and type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}
                )
                if transient and attempt < transient_retries:
                    sleep_for = transient_backoff * (2**attempt)
                    print(
                        f"[llm] transient status={status_code or type(exc).__name__} attempt={attempt + 1}/"
                        f"{transient_retries + 1} sleep={sleep_for:.1f}s model={self.config.model}",
                        flush=True,
                    )
                    time.sleep(sleep_for)
                    attempt += 1
                    continue
                raise

        usage = _usage_fields(response)
        usage_text = "".join(f" {k}={v}" for k, v in usage.items())
        print(
            f"[llm] call model={self.config.model} secs={time.monotonic() - started:.1f} "
            f"limiter_wait={waited_for_limiter:.1f} attempts={attempt + 1}"
            f" reasoning_effort={req.get('reasoning_effort', 'default')}{usage_text}",
            flush=True,
        )

        text = self._extract_text(response)
        if not text:
            raise RuntimeError("OpenAI-compatible provider returned empty content")
        return LLMCallResult(
            text=text,
            provider=self.config.provider,
            model=self.config.model,
            raw=response,
        )


def build_llm_call(config: LLMCallConfig) -> LLMCaller:
    provider = normalize_provider(config.provider)
    if provider in OPENAI_COMPAT_PROVIDER_ALIASES:
        return OpenAICall(config)
    raise RuntimeError(f"Unsupported LM provider={config.provider}.")


def load_api_key(provider: str | None = None) -> str:
    resolved_provider = normalize_provider(provider or infer_provider_from_env())
    if resolved_provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Missing OPENROUTER_API_KEY")
        return key
    if resolved_provider == "google":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY")
        return key
    if resolved_provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Missing OPENAI_API_KEY")
        return key
    raise RuntimeError(f"Unsupported LM provider={provider}.")


def parse_json_text(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, char in enumerate(text):
            if char not in "{[":
                continue
            try:
                value, end = decoder.raw_decode(text[idx:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        raise
