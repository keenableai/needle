import logging
import re
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from itertools import islice
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, urlsplit

import httpx

from needle.shared.retry import error_detail
from needle.shared.search.base import HttpSearchClient, SearchResult, clamped_chars
from needle.shared.search.queryops import parse_iso_date

MAX_SEARCH_INDEX_RESULTS = 1000
MAX_SCHOLAR_RESULTS = 20
MAX_GOOGLE_LIGHT_PAGES = 10
MIN_SNIPPET_CHARS = 50
MAX_SNIPPET_CHARS = 8000
_QUERY_WORD = re.compile(r'(?:"[^"]*"|\S)+')

_LOGGERS = (
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)
_REDACT_LOG: ContextVar[Callable[[str], str] | None] = ContextVar(
    "serpapi_redact_log", default=None
)


class _RedactHttpLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if (redact := _REDACT_LOG.get()) is not None:
            record.msg, record.args = redact(record.getMessage()), ()
        return True


_HTTP_LOG_FILTER = _RedactHttpLog()


def _empty_results(payload: dict[str, Any]) -> bool:
    info = payload.get("search_information")
    state = info.get("organic_results_state") if isinstance(info, dict) else None
    return "hasn't returned any results" in str(payload.get("error", "")).lower() or (
        isinstance(state, str) and state.lower() == "fully empty"
    )


def _api_error(payload: dict[str, Any]) -> Any:
    error = payload.get("error")
    return error if error and not _empty_results(payload) else None


def _make_redactor(api_key: str | None) -> Callable[[str], str] | None:
    if not api_key:
        return None
    variants = {api_key, quote(api_key, safe=""), quote_plus(api_key)}
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(variants, key=len, reverse=True)),
        re.IGNORECASE,
    )
    return lambda text: pattern.sub("[redacted]", text)


def _redact_active(text: str) -> str:
    redact = _REDACT_LOG.get()
    return redact(text) if redact is not None else text


def _extract_scholar_dates(query: str) -> tuple[str, int | None, int | None]:
    kept: list[str] = []
    after_year: int | None = None
    before_year: int | None = None
    for word in _QUERY_WORD.findall(query):
        field, sep, value = word.partition(":")
        key = field.lower()
        if sep and value and key in ("after", "before"):
            parsed = parse_iso_date(value)
            if parsed is not None:
                if key == "after":
                    after_year = parsed.year
                else:
                    before_year = parsed.year
                continue
        kept.append(word)
    return " ".join(kept), after_year, before_year


def _make_validator(
    engine: str, *, include_panels: bool, limit: int
) -> Callable[[Any], str | None]:
    field = "news_results" if engine == "google_news" else "organic_results"

    def validate(payload: Any) -> str | None:
        if not isinstance(payload, dict):
            return "expected a JSON object"
        if field in payload and not isinstance(payload[field], list):
            return f"expected {field} to be a list"
        for result in islice(_results(payload, engine, include_panels=include_panels), limit):
            for value in (result.title, result.snippet, result.published_date):
                if value is not None and not isinstance(value, str):
                    return "expected result titles, snippets and dates to be text"
        return None

    return validate


def _row_url(row: dict[str, Any]) -> str | None:
    url = row.get("link") or row.get("url")
    return url if isinstance(url, str) and url else None


def _kg_url(kg: dict[str, Any]) -> str | None:
    if isinstance(website := kg.get("website"), str) and website:
        return website
    source = kg.get("source")
    if isinstance(source, dict) and isinstance(link := source.get("link"), str) and link:
        return link
    return None


def _serp_results(rows: Iterable[Any]) -> Iterator[SearchResult]:
    for row in rows:
        if not isinstance(row, dict):
            continue
        if (url := _row_url(row)) is not None:
            yield SearchResult(
                url=url,
                title=row.get("title"),
                snippet=row.get("snippet"),
                published_date=row.get("published_date") or row.get("iso_date") or row.get("date"),
            )


def _web_results(payload: dict[str, Any], *, include_panels: bool = True) -> Iterator[SearchResult]:
    if include_panels:
        kg = payload.get("knowledge_graph")
        if isinstance(kg, dict) and (url := _kg_url(kg)) is not None:
            yield SearchResult(url=url, title=kg.get("title"), snippet=kg.get("description"))
        answer = payload.get("answer_box")
        if isinstance(answer, dict) and isinstance(url := answer.get("link"), str) and url:
            yield SearchResult(url=url, title=answer.get("title"), snippet=answer.get("snippet"))
    if isinstance(organic := payload.get("organic_results"), list):
        yield from _serp_results(organic)


def _news_articles(rows: list[Any]) -> Iterator[Any]:
    for row in rows:
        if not isinstance(row, dict):
            continue
        lead_url = _row_url(row)
        if lead_url is not None:
            yield row
        elif (
            isinstance(highlight := row.get("highlight"), dict)
            and (lead_url := _row_url(highlight)) is not None
        ):
            yield highlight
        if isinstance(stories := row.get("stories"), list):
            for story in stories:
                if isinstance(story, dict) and _row_url(story) != lead_url:
                    yield story


def _results(
    payload: dict[str, Any], engine: str, *, include_panels: bool = True
) -> Iterator[SearchResult]:
    if _empty_results(payload):
        return iter(())
    if engine == "google_news":
        return _serp_results(_news_articles(payload.get("news_results") or []))
    return _web_results(payload, include_panels=include_panels)


def _start_offset(url: Any) -> int | None:
    if not isinstance(url, str):
        return None
    try:
        return int(parse_qs(urlsplit(url).query)["start"][0])
    except (KeyError, ValueError):
        return None


class SerpApiClient(HttpSearchClient):
    base_url = "https://serpapi.com"

    def __init__(
        self,
        *,
        api_key: str,
        engine: str = "search_index",
        snippet_chars: int = 0,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(api_key=api_key, timeout_s=timeout_s)
        self.engine = engine
        self.snippet_chars = snippet_chars
        self._redact_error = _redact_active
        for name in _LOGGERS:
            logging.getLogger(name).addFilter(_HTTP_LOG_FILTER)

    async def _fetch_page(
        self,
        params: dict[str, str | int | None],
        redact: Callable[[str], str] | None,
        limit: int,
    ) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
        token = _REDACT_LOG.set(redact)
        try:
            return await self._request_json(
                "GET",
                httpx.URL(f"{self.base_url}/search.json", params=params),
                error_field=_api_error,
                validate=_make_validator(
                    self.engine, include_panels="start" not in params, limit=limit
                ),
            )
        except (httpx.InvalidURL, UnicodeEncodeError) as exc:
            detail = error_detail(str(exc), redact)
            message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            return None, {"error_type": "invalid_query", "error_message": message}
        finally:
            _REDACT_LOG.reset(token)

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        api_key = self.api_key or ""
        redact = _make_redactor(api_key)
        params: dict[str, str | int | None] = {
            "q": query,
            "engine": self.engine,
            "api_key": api_key,
        }
        if self.engine == "google_scholar":
            scholar_q, after_year, before_year = _extract_scholar_dates(query)
            params["q"] = scholar_q
            params["num"] = min(num_results, MAX_SCHOLAR_RESULTS)
            if after_year is not None:
                params["as_ylo"] = after_year
            if before_year is not None:
                params["as_yhi"] = before_year
        elif self.engine == "search_index":
            params["num"] = min(num_results, MAX_SEARCH_INDEX_RESULTS)
            if (
                budget := clamped_chars(self.snippet_chars, MIN_SNIPPET_CHARS, MAX_SNIPPET_CHARS)
            ) is not None:
                params["snippet_chars"] = budget
        elif self.engine not in ("google_light", "google_news"):
            params["num"] = min(num_results, 100)

        if self.engine == "google_light":
            collected: list[SearchResult] = []
            start = 0
            for _ in range(MAX_GOOGLE_LIGHT_PAGES):
                page_params = {**params, "start": start} if start else params
                payload, err = await self._fetch_page(
                    page_params, redact, num_results - len(collected)
                )
                if err is not None:
                    return None, err
                assert payload is not None
                page = list(_results(payload, self.engine, include_panels=start == 0))
                collected += page
                pagination = payload.get("serpapi_pagination")
                next_url = pagination.get("next") if isinstance(pagination, dict) else None
                if len(collected) >= num_results or next_url is None:
                    break
                next_start = _start_offset(next_url)
                if next_start is None or next_start <= start:
                    return None, {
                        "error_type": "bad_json",
                        "error_message": "expected serpapi_pagination.next to advance start",
                    }
                if not page:
                    break
                start = next_start
            return collected[:num_results], None

        payload, err = await self._fetch_page(params, redact, num_results)
        if err is not None:
            return None, err
        assert payload is not None
        return list(islice(_results(payload, self.engine), num_results)), None
