from eegfm_digest.llm import (
    LLMCallConfig,
    LLMRateLimitError,
    OpenAICall,
    load_api_key,
    parse_json_text,
    parse_retry_after_seconds,
    rate_limit_sleep_seconds,
)


def _fake_response(text: str):
    return type(
        "FakeResponse",
        (),
        {
            "choices": [
                type(
                    "FakeChoice",
                    (),
                    {
                        "message": type(
                            "FakeMessage",
                            (),
                            {
                                "content": text,
                            },
                        )()
                    },
                )()
            ]
        },
    )()


class _FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        return self.response


class _FakeClient:
    def __init__(self, completions):
        self.chat = type("FakeChat", (), {"completions": completions})()


def test_openai_call_extract_text_handles_dict_content_parts():
    call = OpenAICall.__new__(OpenAICall)
    response = type(
        "FakeResponse",
        (),
        {
            "choices": [
                type(
                    "FakeChoice",
                    (),
                    {
                        "message": type(
                            "FakeMessage",
                            (),
                            {
                                "content": [
                                    {"type": "text", "text": "{\"decision\":\"accept\"}"},
                                ]
                            },
                        )()
                    },
                )()
            ]
        },
    )()

    assert call._extract_text(response) == "{\"decision\":\"accept\"}"


def test_google_provider_omits_response_format():
    completions = _FakeCompletions(_fake_response("{\"decision\":\"accept\"}"))
    call = OpenAICall.__new__(OpenAICall)
    call.config = LLMCallConfig(
        provider="google",
        api_key="test-key",
        model="gemma-4-31b-it",
        temperature=0.2,
        max_output_tokens=256,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    call._client = _FakeClient(completions)

    result = call.call("prompt", schema={"type": "object"})

    assert result.text == "{\"decision\":\"accept\"}"
    assert "response_format" not in completions.request


def test_openrouter_provider_sets_json_object_response_format():
    completions = _FakeCompletions(_fake_response("{\"decision\":\"accept\"}"))
    call = OpenAICall.__new__(OpenAICall)
    call.config = LLMCallConfig(
        provider="openrouter",
        api_key="test-key",
        model="stepfun/step-3.5-flash:free",
        temperature=0.2,
        max_output_tokens=256,
        base_url="https://openrouter.ai/api/v1",
    )
    call._client = _FakeClient(completions)

    call.call("prompt", schema={"type": "object"})

    assert completions.request["response_format"] == {"type": "json_object"}


def test_load_api_key_uses_gemini_key_for_google_provider(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    assert load_api_key("google") == "gem-key"
    assert load_api_key() == "gem-key"


def test_parse_json_text_extracts_json_object_from_surrounding_text():
    text = "<thought>internal reasoning</thought>{\"decision\":\"accept\",\"confidence\":0.9,\"reasons\":[\"r1\",\"r2\"]}"

    assert parse_json_text(text) == {
        "decision": "accept",
        "confidence": 0.9,
        "reasons": ["r1", "r2"],
    }


def test_parse_retry_after_seconds_from_gemini_message():
    detail = (
        "You exceeded your current quota... limit: 16000, model: gemma-4-31b\n"
        "Please retry in 40.692078921s."
    )
    assert parse_retry_after_seconds(detail) == 40.692078921


def test_parse_retry_after_seconds_from_retry_delay_json():
    detail = '{"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "4s"}]}'
    assert parse_retry_after_seconds(detail) == 4.0


def test_rate_limit_sleep_prefers_provider_retry_info():
    assert rate_limit_sleep_seconds(
        "Please retry in 40s.",
        attempt=0,
        floor_backoff_seconds=5.0,
        max_sleep_seconds=120.0,
    ) == 40.0


def test_rate_limit_sleep_falls_back_to_exponential():
    assert rate_limit_sleep_seconds(
        "no retry hint",
        attempt=2,
        floor_backoff_seconds=5.0,
        max_sleep_seconds=120.0,
    ) == 20.0


def test_openai_call_honors_retry_info_before_succeeding(monkeypatch):
    sleeps: list[float] = []

    class RateLimitedOnce:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                body = (
                    '[{"error":{"code":429,"message":"Quota exceeded. Please retry in 3.5s.",'
                    '"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"3s"}]}}]'
                )
                exc = Exception("rate limited")
                exc.status_code = 429  # type: ignore[attr-defined]
                exc.response = type("R", (), {"text": body, "status_code": 429})()  # type: ignore[attr-defined]
                raise exc
            return _fake_response('{"decision":"accept"}')

    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))
    call = OpenAICall.__new__(OpenAICall)
    call.config = LLMCallConfig(
        provider="google",
        api_key="test-key",
        model="gemma-4-31b-it",
        temperature=0.2,
        max_output_tokens=256,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    completions = RateLimitedOnce()
    call._client = _FakeClient(completions)

    result = call.call("prompt")
    assert result.text == '{"decision":"accept"}'
    assert sleeps == [3.5]
    assert completions.calls == 2


def test_openai_call_raises_after_retries_exhausted(monkeypatch):
    monkeypatch.setenv("LLM_RATE_LIMIT_RETRIES", "1")
    monkeypatch.setenv("LLM_RATE_LIMIT_BACKOFF_SECONDS", "1")
    sleeps: list[float] = []

    class AlwaysLimited:
        def create(self, **kwargs):
            exc = Exception("rate limited")
            exc.status_code = 429  # type: ignore[attr-defined]
            exc.response = type("R", (), {"text": "Please retry in 2s.", "status_code": 429})()  # type: ignore[attr-defined]
            raise exc

    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))
    call = OpenAICall.__new__(OpenAICall)
    call.config = LLMCallConfig(
        provider="google",
        api_key="test-key",
        model="gemma-4-31b-it",
        temperature=0.2,
        max_output_tokens=256,
    )
    call._client = _FakeClient(AlwaysLimited())

    try:
        call.call("prompt")
        raise AssertionError("expected LLMRateLimitError")
    except LLMRateLimitError:
        pass
    assert sleeps == [2.0]


def _google_config(**overrides):
    values = dict(
        provider="google",
        api_key="test-key",
        model="gemma-4-31b-it",
        temperature=0.2,
        max_output_tokens=256,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    values.update(overrides)
    return LLMCallConfig(**values)


def test_openai_client_disables_sdk_retries_and_sets_timeout(monkeypatch):
    import openai

    captured: dict = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.delenv("LLM_TPM_LIMIT", raising=False)
    monkeypatch.delenv("LLM_RPM_LIMIT", raising=False)
    call = OpenAICall(_google_config(timeout_seconds=42.0))

    # SDK retries would hide 429/5xx waits from our logs; `call` owns retries.
    assert captured["max_retries"] == 0
    assert captured["timeout"] == 42.0
    assert call._limiter is None


def test_reasoning_effort_is_sent_when_configured():
    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config(reasoning_effort="minimal")
    completions = _FakeCompletions(_fake_response('{"decision":"accept"}'))
    call._client = _FakeClient(completions)

    call.call("prompt")
    assert completions.request["reasoning_effort"] == "minimal"


def test_reasoning_effort_dropped_after_provider_rejects_it(monkeypatch, capsys):
    monkeypatch.setattr("time.sleep", lambda _s: None)

    class RejectsReasoning:
        def __init__(self):
            self.requests: list[dict] = []

        def create(self, **kwargs):
            self.requests.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                exc = Exception("bad request")
                exc.status_code = 400  # type: ignore[attr-defined]
                exc.body = {"error": {"message": "Thinking level not supported for this model."}}  # type: ignore[attr-defined]
                raise exc
            return _fake_response('{"decision":"accept"}')

    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config(reasoning_effort="minimal")
    completions = RejectsReasoning()
    call._client = _FakeClient(completions)

    assert call.call("prompt").text == '{"decision":"accept"}'
    assert call.call("prompt").text == '{"decision":"accept"}'
    # One rejected request, then the param is never sent again.
    assert ["reasoning_effort" in r for r in completions.requests] == [True, False, False]
    assert "rejected" in capsys.readouterr().out


def test_unrelated_400_is_not_retried():
    class BadRequest:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            exc = Exception("bad request")
            exc.status_code = 400  # type: ignore[attr-defined]
            exc.body = {"error": {"message": "Invalid argument: messages"}}  # type: ignore[attr-defined]
            raise exc

    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config(reasoning_effort="minimal")
    completions = BadRequest()
    call._client = _FakeClient(completions)
    try:
        call.call("prompt")
        raise AssertionError("expected the 400 to propagate")
    except Exception as exc:  # noqa: BLE001
        assert getattr(exc, "status_code", None) == 400
    assert completions.calls == 1


def test_transient_503_is_retried_and_logged(monkeypatch, capsys):
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setenv("LLM_TRANSIENT_BACKOFF_SECONDS", "2")

    class Unavailable:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                exc = Exception("unavailable")
                exc.status_code = 503  # type: ignore[attr-defined]
                raise exc
            return _fake_response('{"decision":"accept"}')

    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config()
    completions = Unavailable()
    call._client = _FakeClient(completions)

    assert call.call("prompt").text == '{"decision":"accept"}'
    assert sleeps == [2.0, 4.0]
    out = capsys.readouterr().out
    assert out.count("[llm] transient status=503") == 2
    assert "[llm] call model=gemma-4-31b-it" in out and "attempts=3" in out


def test_call_log_reports_usage_including_reasoning_tokens(capsys):
    response = _fake_response('{"decision":"accept"}')
    details = type("D", (), {"reasoning_tokens": 700})()
    response.usage = type(  # type: ignore[attr-defined]
        "U",
        (),
        {"prompt_tokens": 1500, "completion_tokens": 900, "total_tokens": 2400, "completion_tokens_details": details},
    )()
    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config()
    call._client = _FakeClient(_FakeCompletions(response))

    call.call("prompt")
    out = capsys.readouterr().out
    assert "prompt_tokens=1500" in out
    assert "completion_tokens=900" in out
    assert "reasoning_tokens=700" in out


class _FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_token_rate_limiter_blocks_when_window_full():
    from eegfm_digest.llm import TokenRateLimiter

    clock = _FakeClock()
    limiter = TokenRateLimiter(tokens_per_minute=10_000, clock=clock, sleep=clock.sleep)
    assert limiter.acquire(4_000) == 0.0
    clock.now += 10
    assert limiter.acquire(4_000) == 0.0
    # 8k used in the window; another 4k must wait for the first call to age out.
    waited = limiter.acquire(4_000)
    assert waited == 50.0
    assert clock.now == 1060.0


def test_token_rate_limiter_enforces_requests_per_minute():
    from eegfm_digest.llm import TokenRateLimiter

    clock = _FakeClock()
    limiter = TokenRateLimiter(requests_per_minute=2, clock=clock, sleep=clock.sleep)
    limiter.acquire(1)
    limiter.acquire(1)
    assert limiter.acquire(1) == 60.0


def test_token_rate_limiter_clamps_oversized_requests():
    from eegfm_digest.llm import TokenRateLimiter

    clock = _FakeClock()
    limiter = TokenRateLimiter(tokens_per_minute=1_000, clock=clock, sleep=clock.sleep)
    # Larger than the whole budget: allowed alone instead of blocking forever.
    assert limiter.acquire(50_000) == 0.0
    assert limiter.acquire(1) == 60.0


def test_token_rate_limiter_pause_blocks_all_callers():
    from eegfm_digest.llm import TokenRateLimiter

    clock = _FakeClock()
    limiter = TokenRateLimiter(tokens_per_minute=100_000, clock=clock, sleep=clock.sleep)
    limiter.pause(30.0)
    assert limiter.acquire(10) == 30.0


def test_shared_rate_limiter_is_shared_per_model(monkeypatch):
    from eegfm_digest.llm import shared_rate_limiter

    monkeypatch.setenv("LLM_TPM_LIMIT", "13000")
    monkeypatch.setenv("LLM_RPM_LIMIT", "25")
    a = shared_rate_limiter("google", "gemma-4-31b-it")
    b = shared_rate_limiter("gemini", "gemma-4-31b-it")
    c = shared_rate_limiter("google", "other-model")
    assert a is not None and a is b and a is not c
    assert (a.tokens_per_minute, a.requests_per_minute) == (13000, 25)
    monkeypatch.setenv("LLM_TPM_LIMIT", "0")
    monkeypatch.setenv("LLM_RPM_LIMIT", "0")
    assert shared_rate_limiter("google", "gemma-4-31b-it") is None


def test_call_acquires_limiter_and_pauses_it_on_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    events: list[tuple[str, float]] = []

    class RecordingLimiter:
        def acquire(self, tokens):
            events.append(("acquire", tokens))
            return 0.0

        def pause(self, seconds):
            events.append(("pause", seconds))

    class LimitedOnce:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                exc = Exception("rate limited")
                exc.status_code = 429  # type: ignore[attr-defined]
                exc.response = type("R", (), {"text": "Please retry in 7s.", "status_code": 429})()  # type: ignore[attr-defined]
                raise exc
            return _fake_response('{"decision":"accept"}')

    call = OpenAICall.__new__(OpenAICall)
    call.config = _google_config()
    call._client = _FakeClient(LimitedOnce())
    call._limiter = RecordingLimiter()

    call.call("x" * 4000)
    assert events == [("acquire", 1000), ("pause", 7.0), ("acquire", 1000)]
