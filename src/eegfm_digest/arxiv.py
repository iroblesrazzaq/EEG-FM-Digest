from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

from .keywords import QUERIES

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
# Upper bound for one retry wait (Retry-After or exponential backoff).
# arXiv 429s on shared CI runner IPs can last minutes, longer than a short
# exponential ladder covers.
ARXIV_MAX_RETRY_SLEEP_SECONDS = 300.0


class ArxivFetchError(RuntimeError):
    """Raised when the arXiv API fails after all retries.

    Distinct from other ``RuntimeError``s so daily-mode callers can decide
    not to advance ``last_successful_run.json`` while leaving partial DB
    state in place for the next run's overlap window to re-process.
    """


def _retry_after_seconds(response: httpx.Response | None) -> float | None:
    if response is None:
        return None
    raw = response.headers.get("Retry-After") if getattr(response, "headers", None) is not None else None
    if not raw:
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None  # HTTP-date form: fall back to exponential backoff
    return value if value >= 0 else None


def _get_with_retries(
    client: httpx.Client,
    params: dict[str, Any],
    *,
    retries: int,
    retry_backoff_seconds: float,
    failure_prefix: str,
    context: str,
) -> httpx.Response:
    """GET the arXiv API, retrying 429/5xx and transport errors.

    Waits for the longer of a numeric ``Retry-After`` and exponential backoff
    from ``retry_backoff_seconds``. Each wait is capped at
    ``ARXIV_MAX_RETRY_SLEEP_SECONDS`` and logged, so throttling is visible
    in job logs instead of surfacing only as a final failure.
    """
    attempt = 0
    while True:
        try:
            resp = client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            retryable = status == 429 or (status is not None and status >= 500)
            attempt += 1
            if (not retryable) or attempt > retries:
                raise ArxivFetchError(
                    f"{failure_prefix} after {attempt} attempts (status={status}, {context})"
                ) from exc
            # Never retry sooner than the backoff schedule: arXiv has sent
            # Retry-After: 0 on a 503 and then 429'd the immediate retry.
            backoff = retry_backoff_seconds * (2 ** (attempt - 1))
            hinted = _retry_after_seconds(exc.response)
            wait = max(hinted, backoff) if hinted is not None else backoff
            reason = f"status={status}"
        except (httpx.ReadTimeout, httpx.TransportError) as exc:
            attempt += 1
            if attempt > retries:
                raise ArxivFetchError(f"{failure_prefix} after {attempt} attempts ({context})") from exc
            wait = retry_backoff_seconds * (2 ** (attempt - 1))
            reason = type(exc).__name__
        wait = min(max(wait, 0.0), ARXIV_MAX_RETRY_SLEEP_SECONDS)
        print(
            f"[arxiv] retry {reason} attempt={attempt}/{retries + 1} sleep={wait:.0f}s ({context})",
            flush=True,
        )
        time.sleep(wait)


_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


def parse_month(month: str) -> tuple[int, int]:
    """Validate a ``YYYY-MM`` string (month 01-12) and return (year, month)."""
    match = _MONTH_RE.match(str(month).strip())
    if not match:
        raise ValueError(f"invalid month {month!r}; expected YYYY-MM with month 01-12")
    return int(match.group(1)), int(match.group(2))


def month_range_desc(start: str, end: str) -> list[str]:
    """Inclusive ``YYYY-MM`` range from ``end`` down to ``start``.

    Both bounds are validated first: an unchecked ``2026-00`` never reaches
    the stop condition and the loop runs until memory is exhausted.
    """
    sy, sm = parse_month(start)
    ey, em = parse_month(end)
    if (sy, sm) > (ey, em):
        raise ValueError(f"start {start} is after end {end}")
    months: list[str] = []
    y, m = ey, em
    while (y, m) >= (sy, sm):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return months


def month_bounds(month: str) -> tuple[datetime, datetime]:
    year, mon = month.split("-")
    start = datetime(int(year), int(mon), 1, tzinfo=timezone.utc)
    if int(mon) == 12:
        end = datetime(int(year) + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(int(year), int(mon) + 1, 1, tzinfo=timezone.utc)
    return start, end


def parse_arxiv_id(raw_id: str) -> tuple[str, int]:
    tail = raw_id.rsplit("/", 1)[-1]
    m = re.match(r"^(?P<base>.+?)(?:v(?P<ver>\d+))?$", tail)
    if not m:
        return tail, 1
    base = m.group("base")
    ver = int(m.group("ver") or 1)
    return base, ver


def fetch_paper_by_id(
    arxiv_id: str,
    connect_timeout_seconds: float = 10.0,
    read_timeout_seconds: float = 60.0,
    retries: int = 2,
    retry_backoff_seconds: float = 2.0,
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Fetch a single paper by arXiv id (``id_list`` query)."""
    created_client = client is None
    client = client or httpx.Client(
        timeout=httpx.Timeout(
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=30.0,
            pool=30.0,
        )
    )
    query_id, _version = parse_arxiv_id(arxiv_id.strip())
    params = {"id_list": query_id}
    try:
        resp = _get_with_retries(
            client,
            params,
            retries=retries,
            retry_backoff_seconds=retry_backoff_seconds,
            failure_prefix="arXiv paper lookup failed",
            context=f"arxiv_id={query_id}",
        )

        root = ET.fromstring(resp.text)
        entry = root.find("atom:entry", ATOM_NS)
        if entry is None:
            return None
        return parse_entry(entry)
    finally:
        if created_client:
            client.close()


def parse_entry(entry: ET.Element) -> dict[str, Any]:
    paper_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
    arxiv_id_base, version = parse_arxiv_id(paper_id)
    categories = [el.attrib.get("term", "") for el in entry.findall("atom:category", ATOM_NS)]
    links = {el.attrib.get("title", ""): el.attrib.get("href", "") for el in entry.findall("atom:link", ATOM_NS)}
    pdf_link = ""
    for el in entry.findall("atom:link", ATOM_NS):
        if el.attrib.get("type") == "application/pdf":
            pdf_link = el.attrib.get("href", "")
            break
    if not pdf_link:
        pdf_link = links.get("pdf", "")

    return {
        "arxiv_id": paper_id.rsplit("/", 1)[-1],
        "arxiv_id_base": arxiv_id_base,
        "version": version,
        "title": " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS)).split()),
        "summary": " ".join((entry.findtext("atom:summary", default="", namespaces=ATOM_NS)).split()),
        "authors": [a.findtext("atom:name", default="", namespaces=ATOM_NS) for a in entry.findall("atom:author", ATOM_NS)],
        "categories": categories,
        "published": entry.findtext("atom:published", default="", namespaces=ATOM_NS),
        "updated": entry.findtext("atom:updated", default="", namespaces=ATOM_NS),
        "links": {
            "abs": paper_id,
            "pdf": pdf_link,
        },
    }


def in_month(published: str, month: str) -> bool:
    dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
    start, end = month_bounds(month)
    return start <= dt < end


def dedupe_latest(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_base: dict[str, dict[str, Any]] = {}
    for p in papers:
        existing = by_base.get(p["arxiv_id_base"])
        if existing is None or int(p.get("version", 1)) > int(existing.get("version", 1)):
            by_base[p["arxiv_id_base"]] = p
    return sorted(by_base.values(), key=lambda x: (x["published"], x["arxiv_id_base"]))


def fetch_query(
    query: str,
    max_results: int,
    rate_limit_seconds: float,
    page_size: int = 100,
    max_start: int = 5000,
    connect_timeout_seconds: float = 10.0,
    read_timeout_seconds: float = 60.0,
    retries: int = 2,
    retry_backoff_seconds: float = 2.0,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    created_client = client is None
    client = client or httpx.Client(
        timeout=httpx.Timeout(connect=connect_timeout_seconds, read=read_timeout_seconds, write=30.0, pool=30.0)
    )
    results: list[dict[str, Any]] = []
    try:
        start = 0
        while start <= max_start and len(results) < max_results:
            chunk = min(page_size, max_results - len(results))
            params = {
                "search_query": query,
                "start": start,
                "max_results": chunk,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            resp = _get_with_retries(
                client,
                params,
                retries=retries,
                retry_backoff_seconds=retry_backoff_seconds,
                failure_prefix="arXiv request failed",
                context=f"start={start}, max_results={chunk}",
            )
            root = ET.fromstring(resp.text)
            entries = root.findall("atom:entry", ATOM_NS)
            parsed = [parse_entry(e) for e in entries]
            results.extend(parsed)
            if len(entries) < chunk:
                break
            start += chunk
            time.sleep(rate_limit_seconds)
    finally:
        if created_client:
            client.close()
    return results


def fetch_month_candidates(
    max_candidates: int,
    month: str,
    rate_limit_seconds: float,
    connect_timeout_seconds: float = 10.0,
    read_timeout_seconds: float = 60.0,
    retries: int = 2,
    retry_backoff_seconds: float = 2.0,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Candidates first submitted in ``month``.

    Uses the same ``submittedDate`` window as daily mode.  Without it the
    newest ``max_candidates`` hits are fetched and filtered client-side,
    which never reaches older months once the query is broad.
    """
    start, end = month_bounds(month)
    return fetch_window_candidates(
        start,
        end,
        max_candidates,
        rate_limit_seconds,
        connect_timeout_seconds=connect_timeout_seconds,
        read_timeout_seconds=read_timeout_seconds,
        retries=retries,
        retry_backoff_seconds=retry_backoff_seconds,
        client=client,
    )


def format_arxiv_datetime(dt: datetime) -> str:
    """Render a datetime for arXiv's ``submittedDate:[...]`` query parameter.

    arXiv accepts ``YYYYMMDDHHMM`` in UTC with minute precision.  Seconds
    are truncated; callers should use inclusive start / inclusive end
    and rely on SQLite deduplication for boundary overlap.
    """
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y%m%d%H%M")


def _in_window(published: str, since: datetime, until: datetime) -> bool:
    dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
    dt = dt.astimezone(timezone.utc)
    return since <= dt < until


def fetch_window_candidates(
    since: datetime,
    until: datetime,
    max_candidates: int,
    rate_limit_seconds: float,
    connect_timeout_seconds: float = 10.0,
    read_timeout_seconds: float = 60.0,
    retries: int = 2,
    retry_backoff_seconds: float = 2.0,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Return candidates with ``submittedDate`` in ``[since, until)``.

    Runs one query per modality group (``keywords.QUERIES``) with the
    ``submittedDate:[...]`` filter appended, then unions and dedupes.
    Each returned paper records ``query_groups`` (which groups matched)
    for keyword-coverage auditing.  ``max_candidates`` caps each group
    query.  Client-side filtering still applies because arXiv's
    minute-precision bounds are coarser than our window.
    """
    if until <= since:
        raise ValueError(f"until ({until!r}) must be strictly greater than since ({since!r})")

    since_utc = since.astimezone(timezone.utc)
    until_utc = until.astimezone(timezone.utc)
    date_filter = (
        f" AND submittedDate:[{format_arxiv_datetime(since_utc)} "
        f"TO {format_arxiv_datetime(until_utc)}]"
    )

    combined: list[dict[str, Any]] = []
    matched_groups: dict[str, list[str]] = {}
    for index, (group, query) in enumerate(QUERIES):
        if index > 0:
            time.sleep(rate_limit_seconds)
        rows = fetch_query(
            query + date_filter,
            max_candidates,
            rate_limit_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            read_timeout_seconds=read_timeout_seconds,
            retries=retries,
            retry_backoff_seconds=retry_backoff_seconds,
            client=client,
        )
        for row in rows:
            groups = matched_groups.setdefault(row["arxiv_id_base"], [])
            if group not in groups:
                groups.append(group)
        combined.extend(rows)

    filtered = [
        p
        for p in combined
        if _in_window(p["published"], since_utc, until_utc)
    ]
    deduped = dedupe_latest(filtered)
    for paper in deduped:
        paper["query_groups"] = list(matched_groups.get(paper["arxiv_id_base"], []))
    return deduped


def group_candidates_by_month(candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Bucket candidates by their published ``YYYY-MM`` so windows that
    straddle a month boundary can be published per-month."""
    out: dict[str, list[dict[str, Any]]] = {}
    for p in candidates:
        published = str(p.get("published", ""))
        if len(published) < 7:
            continue
        key = published[:7]
        out.setdefault(key, []).append(p)
    for month in out:
        out[month] = sorted(out[month], key=lambda x: (x["published"], x["arxiv_id_base"]))
    return out
