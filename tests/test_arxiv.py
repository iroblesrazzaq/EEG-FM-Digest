import httpx
import pytest

from eegfm_digest.arxiv import dedupe_latest, fetch_paper_by_id, fetch_query, in_month, parse_arxiv_id


FEED_ONE_ENTRY = """\
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <updated>2025-01-01T00:00:00Z</updated>
    <published>2025-01-01T00:00:00Z</published>
    <title>Test EEG FM Paper</title>
    <summary>Abstract text.</summary>
    <author><name>Author One</name></author>
    <category term="cs.LG"/>
    <link href="http://arxiv.org/abs/2501.00001v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2501.00001v1" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""

FEED_NO_ENTRIES = """\
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>
"""


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _RetryOnceClient:
    def __init__(self):
        self.calls = 0

    def get(self, _url, params=None):  # noqa: ANN001
        self.calls += 1
        if self.calls == 1:
            raise httpx.ReadTimeout("timed out")
        return _FakeResponse(FEED_ONE_ENTRY)


class _AlwaysTimeoutClient:
    def get(self, _url, params=None):  # noqa: ANN001
        raise httpx.ReadTimeout("timed out")


def test_parse_arxiv_id_version():
    base, ver = parse_arxiv_id("http://arxiv.org/abs/2501.01234v3")
    assert base == "2501.01234"
    assert ver == 3


def test_month_boundaries():
    assert in_month("2025-01-01T00:00:00Z", "2025-01")
    assert in_month("2025-01-31T23:59:59Z", "2025-01")
    assert not in_month("2024-12-31T23:59:59Z", "2025-01")
    assert not in_month("2025-02-01T00:00:00Z", "2025-01")


def test_dedupe_keeps_latest_version():
    rows = [
        {"arxiv_id_base": "2501.00001", "version": 1, "published": "2025-01-02T00:00:00Z"},
        {"arxiv_id_base": "2501.00001", "version": 3, "published": "2025-01-02T00:00:00Z"},
        {"arxiv_id_base": "2501.00002", "version": 1, "published": "2025-01-03T00:00:00Z"},
    ]
    out = dedupe_latest(rows)
    assert len(out) == 2
    keep = [r for r in out if r["arxiv_id_base"] == "2501.00001"][0]
    assert keep["version"] == 3


def test_fetch_query_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda *_args, **_kwargs: None)
    client = _RetryOnceClient()
    rows = fetch_query(
        "all:eeg",
        max_results=1,
        rate_limit_seconds=0,
        retries=2,
        retry_backoff_seconds=0,
        client=client,
    )
    assert client.calls == 2
    assert len(rows) == 1
    assert rows[0]["arxiv_id_base"] == "2501.00001"


def test_fetch_query_raises_after_retry_exhaustion(monkeypatch):
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        fetch_query(
            "all:eeg",
            max_results=1,
            rate_limit_seconds=0,
            retries=2,
            retry_backoff_seconds=0,
            client=_AlwaysTimeoutClient(),
        )


class _SinglePaperClient:
    def __init__(self, text: str):
        self.text = text
        self.params = None

    def get(self, _url, params=None):  # noqa: ANN001
        self.params = params
        return _FakeResponse(self.text)

    def close(self) -> None:
        return None


def test_fetch_paper_by_id_returns_entry():
    client = _SinglePaperClient(FEED_ONE_ENTRY)
    row = fetch_paper_by_id("2501.00001v2", client=client)
    assert row is not None
    assert client.params == {"id_list": "2501.00001"}
    assert row["arxiv_id_base"] == "2501.00001"


def test_fetch_paper_by_id_returns_none_when_missing():
    client = _SinglePaperClient(FEED_NO_ENTRIES)
    assert fetch_paper_by_id("9999.99999", client=client) is None


def _status_error(status: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://export.arxiv.org/api/query")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return httpx.HTTPStatusError(f"{status}", request=request, response=response)


class _ThrottledClient:
    """Fails with the given HTTP errors, then serves one entry."""

    def __init__(self, errors: list[httpx.HTTPStatusError]):
        self.errors = list(errors)
        self.calls = 0

    def get(self, _url, params=None):  # noqa: ANN001
        self.calls += 1
        if self.errors:
            err = self.errors.pop(0)

            class _Failing:
                def raise_for_status(self) -> None:
                    raise err

            return _Failing()
        return _FakeResponse(FEED_ONE_ENTRY)


def test_fetch_query_honors_retry_after_and_caps_it(monkeypatch, capsys):
    sleeps: list[float] = []
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda seconds: sleeps.append(seconds))
    client = _ThrottledClient(
        [_status_error(429, {"Retry-After": "42"}), _status_error(429, {"Retry-After": "9999"})]
    )
    rows = fetch_query("all:eeg", max_results=1, rate_limit_seconds=0, retries=3, retry_backoff_seconds=1, client=client)
    assert len(rows) == 1
    assert sleeps[:2] == [42.0, 300.0]  # then the 0s page-pacing sleep
    out = capsys.readouterr().out
    assert out.count("[arxiv] retry status=429") == 2


def test_fetch_query_backs_off_exponentially_without_retry_after(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda seconds: sleeps.append(seconds))
    client = _ThrottledClient([_status_error(429), _status_error(503), _status_error(429)])
    fetch_query("all:eeg", max_results=1, rate_limit_seconds=0, retries=3, retry_backoff_seconds=15, client=client)
    assert sleeps[:3] == [15.0, 30.0, 60.0]


def test_fetch_query_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda *_a: None)
    client = _ThrottledClient([_status_error(400)])
    with pytest.raises(RuntimeError, match=r"failed after 1 attempts \(status=400, start=0"):
        fetch_query("all:eeg", max_results=1, rate_limit_seconds=0, retries=3, retry_backoff_seconds=1, client=client)
    assert client.calls == 1


def test_retry_after_shorter_than_backoff_does_not_shorten_wait(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda seconds: sleeps.append(seconds))
    client = _ThrottledClient([_status_error(503, {"Retry-After": "0"}), _status_error(429, {"Retry-After": "1"})])
    fetch_query("all:eeg", max_results=1, rate_limit_seconds=0, retries=3, retry_backoff_seconds=15, client=client)
    assert sleeps[:2] == [15.0, 30.0]


def test_fetch_paper_by_id_retries_429(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("eegfm_digest.arxiv.time.sleep", lambda seconds: sleeps.append(seconds))
    client = _ThrottledClient([_status_error(429, {"Retry-After": "5"})])
    paper = fetch_paper_by_id("2501.00001", retries=2, client=client)
    assert paper is not None and paper["arxiv_id_base"] == "2501.00001"
    assert sleeps == [5.0]


@pytest.mark.parametrize("bad", ["2026-00", "2026-13", "2026-1", "26-01", "2026/01", "", "abcd-ef"])
def test_month_range_desc_rejects_invalid_months(bad):
    from eegfm_digest.arxiv import month_range_desc

    # Before validation "2026-00" never hit the stop condition and looped
    # until memory ran out.
    with pytest.raises(ValueError, match="invalid month"):
        month_range_desc("2021-01", bad)
    with pytest.raises(ValueError, match="invalid month"):
        month_range_desc(bad, "2026-11")


def test_month_range_desc_wraps_years_and_rejects_reversed_range():
    from eegfm_digest.arxiv import month_range_desc

    assert month_range_desc("2025-11", "2026-02") == ["2026-02", "2026-01", "2025-12", "2025-11"]
    assert month_range_desc("2026-05", "2026-05") == ["2026-05"]
    with pytest.raises(ValueError, match="after end"):
        month_range_desc("2026-02", "2025-11")
