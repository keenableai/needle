import asyncio
import json
import math
import ssl
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from needle.shared.hf import DEFAULT_DATASET
from needle.shared.retry import (
    RETRY_ATTEMPTS,
    RETRY_BASE_S,
    error_detail,
    send_with_retry,
)

USER_AGENT = "needle/0.1 (contact@keenable.ai)"
ARCHIVE_ROOTS = (
    ("huggingface.co", f"/datasets/{DEFAULT_DATASET}"),
    ("hf.co", f"/datasets/{DEFAULT_DATASET}"),
    ("keenableai.github.io", "/needle"),
    ("github.com", "/keenableai/needle"),
    ("raw.githubusercontent.com", "/keenableai/needle"),
)


KEEPALIVE_EXPIRY_S = 300.0
CONNECT_EVENT = "connection.connect_tcp.started"


def latency_stats(
    latencies_ms: list[float], reconnects: int = 0
) -> dict[str, float | int | list[float]] | None:
    if not latencies_ms:
        return None
    values = sorted(latencies_ms)

    def pct(p: float) -> float:
        return values[max(0, math.ceil(p * len(values)) - 1)]

    return {
        "n": len(values),
        "reconnects": reconnects,
        "mean_ms": round(sum(values) / len(values), 1),
        "p50_ms": round(pct(0.5), 1),
        "p95_ms": round(pct(0.95), 1),
        "samples_ms": [round(v, 1) for v in values],
    }


_REQUEST_TIMES: ContextVar[list[str] | None] = ContextVar("needle_request_times", default=None)


def utc_stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def note_request_time() -> None:
    sink = _REQUEST_TIMES.get()
    if sink is not None:
        sink.append(utc_stamp())


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str | None = None
    snippet: str | None = None
    published_date: str | None = None
    archive: bool = False


DEFAULT_SNIPPET_CHARS = 2000


def clamped_chars(requested: int, lo: int, hi: int) -> int | None:
    return min(max(requested, lo), hi) if requested > 0 else None


def capped_snippet(result: SearchResult, snippet_chars: int) -> str:
    snippet = result.snippet or ""
    return snippet[:snippet_chars] if snippet_chars > 0 else snippet


def is_archive_url(url: str) -> bool:
    try:
        parts = urlsplit(url if "//" in url else f"//{url}")
        host = (parts.hostname or "").removeprefix("www.")
    except ValueError:
        return False
    path = f"{parts.path.lower()}/"
    return any(host == h and path.startswith(f"{root}/") for h, root in ARCHIVE_ROOTS)


def titled_snippet(result: SearchResult, snippet_chars: int) -> str:
    return " ".join(p for p in (result.title, capped_snippet(result, snippet_chars)) if p)


def serp_results(
    payload: Any, *, kg_key: str, ab_key: str, organic_key: str, num_results: int
) -> list[SearchResult]:
    if not isinstance(payload, dict):
        payload = {}
    results: list[SearchResult] = []
    kg = payload.get(kg_key)
    if isinstance(kg, dict) and kg.get("website"):
        results.append(
            SearchResult(url=kg["website"], title=kg.get("title"), snippet=kg.get("description"))
        )
    ab = payload.get(ab_key)
    if isinstance(ab, dict) and ab.get("link"):
        results.append(
            SearchResult(url=ab["link"], title=ab.get("title"), snippet=ab.get("snippet"))
        )
    organic = payload.get(organic_key)
    for r in organic if isinstance(organic, list) else []:
        if not isinstance(r, dict) or not r.get("link"):
            continue
        results.append(
            SearchResult(
                url=r["link"],
                title=r.get("title"),
                snippet=r.get("snippet"),
                published_date=r.get("date"),
            )
        )
    return results[:num_results]


class SearchClient(Protocol):
    engine: str
    latencies_ms: list[float]
    reconnects: int

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]: ...

    async def aclose(self) -> None: ...

    def set_max_concurrency(self, max_concurrency: int) -> None: ...


@dataclass(frozen=True)
class SearchRun:
    results: list[SearchResult] | None
    error: dict[str, str] | None
    queried_at: str | None = None


async def _one_search(client: "SearchClient", text: str, num_results: int) -> SearchRun:
    sink: list[str] = []
    token = _REQUEST_TIMES.set(sink)
    try:
        results, error = await client.search(text, num_results=num_results)
    finally:
        _REQUEST_TIMES.reset(token)
    if results:
        results = [replace(r, archive=True) if is_archive_url(r.url) else r for r in results]
    return SearchRun(results=results, error=error, queried_at=sink[0] if sink else None)


async def search_all(
    engines: dict[str, "SearchClient"],
    texts: list[str],
    *,
    num_results: int,
) -> list[list[SearchRun]]:
    async with asyncio.TaskGroup() as group:
        tasks = [
            [
                group.create_task(_one_search(client, text, num_results))
                for client in engines.values()
            ]
            for text in texts
        ]
    return [[task.result() for task in row] for row in tasks]


class SourceError(Exception):
    pass


class HttpSearchClient:
    engine: str = ""
    base_url: str = ""
    default_headers: dict[str, str] = {}
    ssl_context: ssl.SSLContext | bool = True
    retry_attempts: int = RETRY_ATTEMPTS
    retry_base_s: float = RETRY_BASE_S
    min_interval_s: float = 0.0

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_concurrency: int = 1,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.api_key = api_key
        self._redact_error: Callable[[str], str] | None = None
        if base_url is not None:
            self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.latencies_ms: list[float] = []
        self.reconnects = 0
        self._warm = False
        self._client: httpx.AsyncClient | None = None
        self._sem = asyncio.Semaphore(max_concurrency)
        self._next_send_at = 0.0

    def set_max_concurrency(self, max_concurrency: int) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._sem = asyncio.Semaphore(max_concurrency)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._warm = False
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s,
                headers=self.default_headers,
                verify=self.ssl_context,
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=KEEPALIVE_EXPIRY_S,
                ),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _pace(self) -> None:
        now = time.monotonic()
        wait = self._next_send_at - now
        self._next_send_at = max(now, self._next_send_at) + self.min_interval_s
        if wait > 0:
            await asyncio.sleep(wait)

    async def _send(
        self, method: str, url: str, **kwargs: Any
    ) -> tuple[httpx.Response | None, float | None, dict[str, str] | None]:
        elapsed_ms: float | None = None

        async def send() -> httpx.Response:
            nonlocal elapsed_ms
            await self._pace()
            note_request_time()
            http = self._http()
            warming = not self._warm
            connected = False

            async def trace(event: str, info: dict[str, Any]) -> None:
                nonlocal connected
                connected = connected or event == CONNECT_EVENT

            started = time.perf_counter()
            resp = await http.request(method, url, extensions={"trace": trace}, **kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._warm = True
            if connected and warming:
                elapsed_ms = None
            elif connected:
                self.reconnects += 1
            return resp

        async with self._sem:
            resp, err = await send_with_retry(
                send,
                attempts=self.retry_attempts,
                base_s=self.retry_base_s,
                redact_error=self._redact_error,
            )
        if resp is None:
            assert err is not None
            return None, None, {"error_type": err[0], "error_message": err[1]}
        return resp, elapsed_ms, None

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        error_field: str | Callable[[dict[str, Any]], Any] | None = None,
        validate: Callable[[Any], str | None] | None = None,
        latency_sink: list[float | None] | None = None,
        **kwargs: Any,
    ) -> tuple[Any, dict[str, str] | None]:
        resp, elapsed_ms, err = await self._send(method, url, **kwargs)
        if resp is None:
            return None, err
        if resp.status_code != 200:
            return None, {
                "error_type": "http_error",
                "error_message": f"{resp.status_code}: {error_detail(resp.text, self._redact_error)}",
            }
        try:
            payload = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            return None, {
                "error_type": "bad_json",
                "error_message": error_detail(str(exc), self._redact_error),
            }
        if error_field and isinstance(payload, dict):
            problem = error_field(payload) if callable(error_field) else payload.get(error_field)
            if problem:
                return None, {
                    "error_type": "api_error",
                    "error_message": error_detail(str(problem), self._redact_error),
                }
        if validate is not None and (problem := validate(payload)) is not None:
            return None, {
                "error_type": "bad_json",
                "error_message": error_detail(problem, self._redact_error),
            }
        if latency_sink is not None:
            latency_sink.append(elapsed_ms)
        elif elapsed_ms is not None:
            self.latencies_ms.append(elapsed_ms)
        return payload, None

    async def _request_text(
        self, url: str, *, params: dict[str, Any] | None = None
    ) -> tuple[str | None, dict[str, str] | None]:
        resp, _, err = await self._send("GET", url, params=params, follow_redirects=True)
        if resp is None:
            return None, err
        if resp.status_code != 200:
            return None, {
                "error_type": "http_error",
                "error_message": f"{resp.status_code}: {error_detail(resp.text, self._redact_error)}",
            }
        return resp.text, None

    async def _get_text(self, url: str, *, params: dict[str, Any] | None = None) -> str | None:
        text, _ = await self._request_text(url, params=params)
        return text
