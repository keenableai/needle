import asyncio
import json
import logging
import re
import threading
from datetime import UTC, date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from string import ascii_lowercase
from urllib.parse import quote, quote_plus

import httpx
import pytest

from needle.shared.retry import MAX_ERROR_CHARS, RATE_LIMIT_ATTEMPTS, RETRY_ATTEMPTS
from needle.shared.search import (
    BraveClient,
    BraveLlmContextClient,
    CeramicClient,
    ChatGptSearchClient,
    ClaudeSearchClient,
    ContextDevClient,
    DeepSeekClient,
    EpochalClient,
    ExaClient,
    FirecrawlClient,
    JinaClient,
    KagiClient,
    KeenableClient,
    LinkupClient,
    OctenClient,
    OctenPremierClient,
    ParallelClient,
    PerplexityClient,
    SearchApiClient,
    SearchResult,
    SeltzClient,
    SerpApiClient,
    SerperClient,
    SofyaClient,
    TavilyClient,
    TinyFishClient,
    WebIqClient,
    YepClient,
    YouClient,
    build_search_clients,
    latency_stats,
    llmsearch,
    search_all,
)
from needle.shared.search import base as search_base
from needle.shared.search import sofya as search_sofya
from needle.shared.search.context import _freshness
from needle.shared.search.factory import ENGINES
from needle.shared.search.queryops import parse_ops

OPS_QUERY = "acme filing site:sec.gov after:2026-06-01 before:2026-06-30"
SERPAPI_TEST_KEY = "SENTINEL_SERP_KEY_99 +/"


def _canned(payload):
    calls = {}

    async def fake(method, url, **kwargs):
        calls["method"] = method
        calls["url"] = url
        calls.update(kwargs)
        return payload, None

    return fake, calls


def test_search_result_defaults():
    r = SearchResult(url="https://ex.com")
    assert r.title is None and r.snippet is None and r.published_date is None


async def test_keenable_maps_fields_and_truncates(monkeypatch):
    payload = {
        "results": [
            {"url": "https://a", "title": "A", "snippet": "sa", "published_at": "2026-07-01"},
            {"url": "https://b", "title": "B", "description": "db"},
            {"title": "no url"},
        ]
    }
    c = KeenableClient()
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hello", num_results=1)
    assert err is None
    assert len(results) == 1
    assert results[0].url == "https://a"
    assert results[0].snippet == "sa"
    assert results[0].published_date == "2026-07-01"
    assert calls["url"].endswith("/v1/search/public")
    assert calls["json"] == {"query": "hello", "mode": "pro"}
    assert calls["headers"] == {"X-Keenable-Title": "keenbench"}


@pytest.mark.parametrize("chars,expected", [(50, 180), (20000, 10000), (0, None)])
async def test_keenable_clamps_snippet_chars(monkeypatch, chars, expected):
    c = KeenableClient(snippet_chars=chars)
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert calls["json"].get("snippet_max_length") == expected


async def test_keenable_snippet_falls_back_to_description(monkeypatch):
    c = KeenableClient(api_key="k")
    fake, calls = _canned({"results": [{"url": "https://b", "description": "db"}]})
    monkeypatch.setattr(c, "_request_json", fake)
    results, _ = await c.search("q")
    assert results[0].snippet == "db"
    assert calls["url"].endswith("/v1/search")
    assert calls["headers"] == {"X-Keenable-Title": "keenbench", "X-API-Key": "k"}


@pytest.mark.parametrize("search_type", ["auto", "instant", "lite"])
async def test_exa_maps_fields_and_builds_body(monkeypatch, search_type):
    payload = {
        "results": [
            {
                "url": "https://a",
                "title": "A",
                "text": "body",
                "publishedDate": "2023-01-01",
                "score": 0.42,
            },
        ]
    }
    c = ExaClient(api_key="x", search_type=search_type)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert results[0].url == "https://a"
    assert results[0].snippet == "body"
    assert results[0].published_date == "2023-01-01"
    assert calls["json"] == {
        "query": "hi",
        "numResults": 5,
        "type": search_type,
        "contents": {"highlights": {"maxCharacters": 10000}},
    }
    assert calls["headers"] == {"x-api-key": "x"}


async def test_exa_omits_contents_when_highlights_and_text_disabled(monkeypatch):
    c = ExaClient(api_key="x", highlights=False, include_text=False)
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert "contents" not in calls["json"]


@pytest.mark.parametrize("chars,expected", [(500, 500), (2000, 2000), (20000, 10000), (0, 10000)])
async def test_exa_clamps_highlight_chars(monkeypatch, chars, expected):
    c = ExaClient(api_key="x", highlight_chars=chars)
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert calls["json"]["contents"] == {"highlights": {"maxCharacters": expected}}


async def test_exa_uses_text_when_highlights_disabled(monkeypatch):
    c = ExaClient(api_key="x", highlights=False, include_text=True)
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert calls["json"]["contents"] == {"text": True}


async def test_exa_highlights_mode(monkeypatch):
    c = ExaClient(api_key="x", highlight_chars=500)
    payload = {"results": [{"url": "https://a", "highlights": ["one", "two"]}]}
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert calls["json"]["contents"] == {"highlights": {"maxCharacters": 500}}
    assert results[0].snippet == "one\ntwo"


async def test_exa_translates_query_operators(monkeypatch):
    c = ExaClient(api_key="x")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search(OPS_QUERY)

    assert calls["json"]["query"] == "acme filing"
    assert calls["json"]["includeDomains"] == ["sec.gov"]
    assert calls["json"]["startPublishedDate"] == "2026-06-01T00:00:00.000Z"
    assert calls["json"]["endPublishedDate"] == "2026-06-30T23:59:59.999Z"


async def test_searchapi_maps_kg_answer_box_and_organic(monkeypatch):
    payload = {
        "knowledge_graph": {"website": "https://kg", "title": "KG", "description": "dk"},
        "answer_box": {"link": "https://ab", "title": "AB", "snippet": "sa"},
        "organic_results": [
            {"link": "https://a", "title": "A", "snippet": "so", "date": "Mar 3, 2026"},
            {"title": "no link"},
        ],
    }
    c = SearchApiClient(api_key="k", engine="google")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=3)
    assert err is None
    assert [r.url for r in results] == ["https://kg", "https://ab", "https://a"]
    assert results[2].published_date == "Mar 3, 2026"
    assert calls["method"] == "GET"
    assert calls["params"] == {"q": "hi", "num": 3, "engine": "google"}
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_searchapi_clamps_num(monkeypatch):
    c = SearchApiClient(api_key="k", engine="bing")
    fake, calls = _canned({"organic_results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi", num_results=100)
    assert calls["params"]["num"] == 50


def _no_results_http(message):
    class FakeResp:
        status_code = 200

        def json(self):
            return {"error": message}

    class FakeHttp:
        async def request(self, method, url, **kwargs):
            return FakeResp()

    return FakeHttp()


async def test_request_json_error_field(monkeypatch):
    c = SearchApiClient(api_key="k", engine="bing")
    monkeypatch.setattr(c, "_http", lambda: _no_results_http("invalid key"))
    results, err = await c.search("q")
    assert results is None
    assert err == {"error_type": "api_error", "error_message": "invalid key"}
    assert c.latencies_ms == []


@pytest.mark.parametrize(
    "query",
    [
        "acme site:sec.gov",
        'acme "annual report"',
        "acme “annual report” comments",
        "acme after:2026-01-01 before:2026-04-01",
    ],
)
async def test_searchapi_empty_results_exempt_for_operator_queries(monkeypatch, query):
    c = SearchApiClient(api_key="k", engine="google")
    monkeypatch.setattr(c, "_http", lambda: _no_results_http("Google didn't return any results."))
    results, err = await c.search(query)
    assert err is None
    assert results == []
    assert c.latencies_ms == []


async def test_searchapi_empty_results_still_error_for_plain_query(monkeypatch):
    c = SearchApiClient(api_key="k", engine="bing")
    monkeypatch.setattr(c, "_http", lambda: _no_results_http("Bing didn't return any results."))
    results, err = await c.search("acme annual report")
    assert results is None
    assert err == {"error_type": "api_error", "error_message": "Bing didn't return any results."}


async def test_searchapi_real_error_not_masked_by_operator(monkeypatch):
    c = SearchApiClient(api_key="k", engine="google")
    monkeypatch.setattr(c, "_http", lambda: _no_results_http("invalid api key"))
    results, err = await c.search("acme site:sec.gov")
    assert results is None
    assert err == {"error_type": "api_error", "error_message": "invalid api key"}


async def test_serper_maps_kg_answer_box_and_organic(monkeypatch):
    payload = {
        "knowledgeGraph": {"website": "https://kg", "title": "KG", "description": "dk"},
        "answerBox": {"link": "https://ab", "title": "AB", "snippet": "sa"},
        "organic": [
            {"link": "https://a", "title": "A", "snippet": "so", "date": "Mar 3, 2026"},
            {"title": "no link"},
        ],
    }
    c = SerperClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=3)
    assert err is None
    assert [r.url for r in results] == ["https://kg", "https://ab", "https://a"]
    assert results[2].published_date == "Mar 3, 2026"
    assert calls["method"] == "POST"
    assert calls["url"] == "https://google.serper.dev/search"
    assert calls["json"] == {"q": "hi", "num": 3, "gl": "us", "hl": "en"}
    assert calls["headers"] == {"X-API-KEY": "k", "Content-Type": "application/json"}


async def test_serper_tolerates_malformed_payload(monkeypatch):
    payload = {
        "knowledgeGraph": "not a dict",
        "answerBox": ["not", "a", "dict"],
        "organic": [None, "junk", {"link": "https://a", "title": "A"}, 7],
    }
    c = SerperClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert err is None
    assert [r.url for r in results] == ["https://a"]

    fake, _ = _canned({"organic": "not a list"})
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert err is None
    assert results == []


async def test_serper_empty_results_not_an_error(monkeypatch):
    c = SerperClient(api_key="k")
    fake, _ = _canned({"organic": []})
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("acme annual report")
    assert err is None
    assert results == []


def _mock_serpapi_transport(client, handler):
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.retry_base_s = 0


@pytest.mark.parametrize(
    "name,engine,num,snippet_chars,field",
    [
        ("serpapi", "search_index", "150", "500", "organic_results"),
        ("serpapi-google", "google_light", None, None, "organic_results"),
        ("serpapi-scholar", "google_scholar", "20", None, "organic_results"),
        ("serpapi-news", "google_news", None, None, "news_results"),
    ],
)
async def test_serpapi_engine_dispatch(
    monkeypatch, caplog, name, engine, num, snippet_chars, field
):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SERPAPI_API_KEY"):
        build_search_clients([name])
    monkeypatch.setenv("SERPAPI_API_KEY", SERPAPI_TEST_KEY)
    clients = build_search_clients([name], snippet_chars=500)
    client = clients[name]
    caplog.set_level(logging.INFO, logger="httpx")
    query = '"needle benchmark" site:github.com after:2020-04-01 before:2025-03-01'
    archive = "https://github.com/keenableai/needle/tree/main"

    def respond(request):
        assert request.method == "GET"
        assert request.url.copy_with(query=None) == "https://serpapi.com/search.json"
        params = {"q": query, "engine": engine, "api_key": SERPAPI_TEST_KEY}
        if num is not None:
            params["num"] = num
        if snippet_chars is not None:
            params["snippet_chars"] = snippet_chars
        if engine == "google_scholar":
            params.update(q='"needle benchmark" site:github.com', as_ylo="2020", as_yhi="2025")
        assert dict(request.url.params) == params
        return httpx.Response(
            200,
            json={
                field: [
                    {"title": "No URL"},
                    {"link": 17, "title": "Malformed URL"},
                    {
                        "url": archive,
                        "title": "Needle",
                        "snippet": "Retrieval benchmark",
                        "published_date": "2026-12-29",
                    },
                    {"link": "https://example.com/result", "title": "Result", "date": "Dec 29"},
                ],
            },
        )

    _mock_serpapi_transport(client, respond)
    try:
        [[run]] = await search_all(clients, [query], num_results=150)
    finally:
        await client.aclose()
    assert run.error is None
    assert run.results == [
        SearchResult(archive, "Needle", "Retrieval benchmark", "2026-12-29", archive=True),
        SearchResult("https://example.com/result", "Result", published_date="Dec 29"),
    ]
    assert "HTTP Request: GET https://serpapi.com/search.json?" in caplog.text
    assert SERPAPI_TEST_KEY not in caplog.text and quote_plus(SERPAPI_TEST_KEY) not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        {"search_metadata": {"status": "Success"}, "error": "Google hasn't returned any results."},
        {
            "search_metadata": {"status": "Success"},
            "search_information": {"organic_results_state": "Fully empty"},
            "error": "No matching pages",
        },
        {
            "search_information": {"organic_results_state": "Fully empty"},
            "knowledge_graph": {"website": "https://example.com/entity"},
        },
    ],
)
async def test_serpapi_http_200_empty_results(payload):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY)
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        assert await client.search("rare query") == ([], None)
    finally:
        await client.aclose()


async def test_serpapi_keeps_corrected_spelling_results():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    payload = {
        "search_information": {"organic_results_state": "Empty showing fixed spelling results"},
        "organic_results": [{"link": "https://example.com/corrected", "title": "Corrected result"}],
    }
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        assert await client.search("tyop") == (
            [SearchResult("https://example.com/corrected", "Corrected result")],
            None,
        )
    finally:
        await client.aclose()


@pytest.mark.parametrize("payload", [[], None])
async def test_serpapi_rejects_non_object_payload(payload):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY)
    _mock_serpapi_transport(
        client, lambda request: httpx.Response(200, content=json.dumps(payload))
    )
    try:
        assert await client.search("hello") == (
            None,
            {"error_type": "bad_json", "error_message": "expected a JSON object"},
        )
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "failure,error_type,prefix",
    [
        ("unauthorized", "http_error", "401: "),
        ("unavailable", "http_error", "503: "),
        ("transport", "transport", "ConnectError: "),
        ("api_error", "api_error", ""),
    ],
)
async def test_serpapi_redacts_raw_and_encoded_key(caplog, failure, error_type, prefix):
    caplog.set_level(logging.DEBUG)
    variants = (SERPAPI_TEST_KEY, quote(SERPAPI_TEST_KEY, safe=""), quote_plus(SERPAPI_TEST_KEY))
    message = "Invalid API key " + " ".join(variants)

    def respond(request):
        logging.getLogger("httpcore.http11").debug("Failure: %s", message)
        if failure == "transport":
            raise httpx.ConnectError(message, request=request)
        if failure == "api_error":
            return httpx.Response(200, json={"error": message})
        return httpx.Response(401 if failure == "unauthorized" else 503, text=message)

    client = SerpApiClient(api_key=SERPAPI_TEST_KEY)
    _mock_serpapi_transport(client, respond)
    try:
        results, error = await client.search("hello")
    finally:
        await client.aclose()
    assert results is None
    assert error == {
        "error_type": error_type,
        "error_message": prefix + "Invalid API key [redacted] [redacted] [redacted]",
    }
    assert "Failure: Invalid API key [redacted]" in caplog.text
    assert all(key not in caplog.text for key in variants)


async def test_serpapi_redacts_before_truncating_error():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY)
    padding = "x" * (MAX_ERROR_CHARS - len("SENTINEL_SERP"))
    _mock_serpapi_transport(
        client, lambda request: httpx.Response(401, text=padding + SERPAPI_TEST_KEY)
    )
    try:
        results, error = await client.search("hello")
    finally:
        await client.aclose()
    assert results is None
    assert error == {"error_type": "http_error", "error_message": f"401: {padding}[redacted]"}


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {
                "news_results": [
                    {
                        "stories": [
                            {
                                "link": "https://example.com/story",
                                "date": "12/29/2026, 8:00 AM, -0500 EST",
                                "iso_date": "2026-12-29",
                            }
                        ]
                    },
                    {"link": "https://example.com/later"},
                ],
                "organic_results": [{"link": "https://example.com/organic"}],
            },
            [SearchResult("https://example.com/story", published_date="2026-12-29")],
        ),
        ({"news_results": [], "organic_results": [{"link": "https://example.com/organic"}]}, []),
        ({"organic_results": [{"link": "https://example.com/organic"}]}, []),
    ],
)
async def test_serpapi_news_caps_and_ignores_non_news_results(payload, expected):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_news")
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        assert await client.search("hello", num_results=1) == (expected, None)
    finally:
        await client.aclose()


async def test_serpapi_preserves_web_serp_priority():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    payload = {
        "knowledge_graph": {"website": "https://example.com/entity", "description": "Entity"},
        "answer_box": {"link": "https://example.com/answer", "snippet": "Answer"},
        "organic_results": [{"link": "https://example.com/organic"}],
    }
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        assert await client.search("hello", num_results=2) == (
            [
                SearchResult("https://example.com/entity", snippet="Entity"),
                SearchResult("https://example.com/answer", snippet="Answer"),
            ],
            None,
        )
    finally:
        await client.aclose()


async def test_serpapi_knowledge_graph_falls_back_to_source_link():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="search_index")
    payload = {
        "knowledge_graph": {
            "title": "SerpApi",
            "description": "Search API",
            "source": {"name": "serpapi.com", "link": "https://example.com/panel-source"},
        },
        "organic_results": [{"link": "https://example.com/organic"}],
    }
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        assert await client.search("serpapi", num_results=1) == (
            [SearchResult("https://example.com/panel-source", "SerpApi", "Search API")],
            None,
        )
    finally:
        await client.aclose()


async def test_serpapi_redacts_rotated_api_key(caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    rotated = "ROTATED_KEY+WITH/SPECIAL=42"
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY)
    client.api_key = rotated

    def respond(request):
        assert request.url.params["api_key"] == rotated
        return httpx.Response(401, text=f"Rejected {rotated} {quote(rotated, safe='')}")

    _mock_serpapi_transport(client, respond)
    try:
        results, error = await client.search("hello")
    finally:
        await client.aclose()
    assert results is None
    assert error == {
        "error_type": "http_error",
        "error_message": "401: Rejected [redacted] [redacted]",
    }
    for variant in (rotated, quote(rotated, safe=""), quote_plus(rotated)):
        assert variant not in caplog.text
        assert variant not in error["error_message"]


@pytest.mark.parametrize(
    "query,expected_q,expected_ylo,expected_yhi",
    [
        (
            "graph models site:arxiv.org/abs/ after:2020-01-01",
            "graph models site:arxiv.org/abs/",
            "2020",
            None,
        ),
        (
            "site:a.org OR site:b.org after:2021-06-01 before:2024-12-31",
            "site:a.org OR site:b.org",
            "2021",
            "2024",
        ),
        (
            '"using after:2020-01-01 in  searches" before:2024-12-31',
            '"using after:2020-01-01 in  searches"',
            None,
            "2024",
        ),
    ],
)
async def test_serpapi_scholar_preserves_site_paths_and_or_order(
    query, expected_q, expected_ylo, expected_yhi
):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_scholar")

    def respond(request):
        params = dict(request.url.params)
        assert params["q"] == expected_q
        assert params.get("as_ylo") == expected_ylo
        assert params.get("as_yhi") == expected_yhi
        return httpx.Response(200, json={"organic_results": []})

    _mock_serpapi_transport(client, respond)
    try:
        assert await client.search(query) == ([], None)
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "group,expected_urls",
    [
        (
            {
                "link": "https://example.com/lead",
                "title": "Lead",
                "stories": [
                    {"link": "https://example.com/story-1"},
                    {"link": "https://example.com/story-2"},
                ],
            },
            [
                "https://example.com/lead",
                "https://example.com/story-1",
                "https://example.com/story-2",
            ],
        ),
        (
            {
                "highlight": {"link": "https://example.com/highlight", "title": "Highlight"},
                "stories": [
                    {"link": "https://example.com/highlight"},
                    {"link": "https://example.com/story-1"},
                    {"link": "https://example.com/story-2"},
                ],
            },
            [
                "https://example.com/highlight",
                "https://example.com/story-1",
                "https://example.com/story-2",
            ],
        ),
    ],
)
async def test_serpapi_news_emits_lead_or_highlight_then_stories(group, expected_urls):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_news")
    payload = {"news_results": [group, {"link": "https://example.com/later"}]}
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        results, err = await client.search("topic", num_results=3)
    finally:
        await client.aclose()
    assert err is None
    assert [r.url for r in results] == expected_urls


async def test_serpapi_google_light_paginates_to_k_and_preserves_concurrent_latencies():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    client.set_max_concurrency(4)
    seen_starts: dict[str, list[str | None]] = {}

    def respond(request):
        assert "num" not in request.url.params
        q = request.url.params["q"]
        start = request.url.params.get("start")
        seen_starts.setdefault(q, []).append(start)
        offset = int(start or "0")
        rows: list[dict[str, object]] = [
            {"link": f"https://example.com/{q}-{offset + i}"} for i in range(8)
        ]
        if offset:
            rows[7]["snippet"] = ["past the cutoff"]
        body: dict[str, object] = {
            "organic_results": rows,
            "serpapi_pagination": {
                "next": f"https://serpapi.com/search.json?engine=google_light&start={offset + 8}",
            },
        }
        if offset:
            body["answer_box"] = {"link": "https://example.com/unused", "snippet": ["unused"]}
        return httpx.Response(200, json=body)

    _mock_serpapi_transport(client, respond)
    try:
        runs = await search_all(
            {"serpapi-google": client}, ["q1", "q2", "q3", "q4"], num_results=15
        )
    finally:
        await client.aclose()
    for q, [run] in zip(("q1", "q2", "q3", "q4"), runs, strict=True):
        assert run.error is None
        assert seen_starts[q] == [None, "8"]
        assert [r.url for r in run.results] == [f"https://example.com/{q}-{i}" for i in range(15)]
    assert len(client.latencies_ms) == 8


async def test_serpapi_google_light_keeps_duplicate_results():
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    urls = [f"https://example.com/{name}" for name in "aabc"]
    payload = {"organic_results": [{"link": url} for url in urls]}
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        results, err = await client.search("query", num_results=3)
    finally:
        await client.aclose()
    assert err is None
    assert [r.url for r in results] == urls[:3]


@pytest.mark.parametrize("next_url", ["?start=0", "?start=x", "?q=no-start", "http://[", 7])
async def test_serpapi_google_light_reports_a_next_page_that_does_not_advance(next_url):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "organic_results": [{"link": "https://example.com/a"}],
                "serpapi_pagination": {"next": next_url},
            },
        )

    _mock_serpapi_transport(client, respond)
    try:
        assert await client.search("query", num_results=1) == (
            [SearchResult("https://example.com/a")],
            None,
        )
        assert await client.search("query", num_results=2) == (
            None,
            {
                "error_type": "bad_json",
                "error_message": "expected serpapi_pagination.next to advance start",
            },
        )
    finally:
        await client.aclose()
    assert calls == 2


@pytest.mark.parametrize("rows", [[], [{"title": "No link"}]])
@pytest.mark.parametrize("next_url,fails", [("?start=x", True), ("?start=2", False), (None, False)])
async def test_serpapi_google_light_checks_next_on_a_page_without_results(rows, next_url, fails):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="google_light")
    first = {
        "organic_results": [{"link": "https://example.com/a"}],
        "serpapi_pagination": {"next": "?start=1"},
    }
    second = {
        "organic_results": rows,
        "serpapi_pagination": {} if next_url is None else {"next": next_url},
    }
    starts = []

    def respond(request):
        starts.append(request.url.params.get("start"))
        return httpx.Response(200, json=second if starts[-1] else first)

    _mock_serpapi_transport(client, respond)
    try:
        results, err = await client.search("query", num_results=5)
    finally:
        await client.aclose()
    assert starts == [None, "1"]
    if fails:
        assert results is None
        assert err["error_type"] == "bad_json"
    else:
        assert (results, err) == ([SearchResult("https://example.com/a")], None)


@pytest.mark.parametrize("engine", ["google_light", "search_index"])
async def test_serpapi_ignores_malformed_rows_past_the_cutoff(engine):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine=engine)
    rows = [{"link": f"https://example.com/{i}"} for i in range(3)]
    rows[2]["snippet"] = ["text"]
    _mock_serpapi_transport(
        client, lambda request: httpx.Response(200, json={"organic_results": rows})
    )
    try:
        kept, kept_err = await client.search("query", num_results=2)
        dropped, dropped_err = await client.search("query", num_results=3)
    finally:
        await client.aclose()
    assert kept_err is None
    assert [r.url for r in kept] == ["https://example.com/0", "https://example.com/1"]
    assert dropped is None
    assert dropped_err["error_type"] == "bad_json"


@pytest.mark.parametrize(
    "snippet_chars,expected",
    [(0, None), (10, "50"), (500, "500"), (20000, "8000")],
)
async def test_serpapi_search_index_clamps_snippet_chars(snippet_chars, expected):
    client = SerpApiClient(
        api_key=SERPAPI_TEST_KEY, engine="search_index", snippet_chars=snippet_chars
    )

    def respond(request):
        assert request.url.params.get("snippet_chars") == expected
        assert request.url.params.get("num") == "1000"
        return httpx.Response(200, json={"organic_results": []})

    _mock_serpapi_transport(client, respond)
    try:
        assert await client.search("query", num_results=1500) == ([], None)
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "engine,payload,field",
    [
        ("search_index", {"organic_results": {"link": "https://example.org"}}, "organic_results"),
        ("google_news", {"news_results": {"link": "https://example.org"}}, "news_results"),
    ],
)
async def test_serpapi_rejects_non_list_result_collection(engine, payload, field):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine=engine)
    _mock_serpapi_transport(client, lambda request: httpx.Response(200, json=payload))
    try:
        results, err = await client.search("query")
    finally:
        await client.aclose()
    assert results is None
    assert err == {"error_type": "bad_json", "error_message": f"expected {field} to be a list"}
    assert client.latencies_ms == []


@pytest.mark.parametrize(
    "bad_query,bad_row,error_type",
    [
        ("x" * 70_000, {}, "invalid_query"),
        ("lone surrogate \ud800", {}, "invalid_query"),
        ("bad snippet", {"snippet": ["text"]}, "bad_json"),
        ("bad title", {"title": {"text": "Title"}}, "bad_json"),
        ("bad date", {"date": ["Dec 29"]}, "bad_json"),
    ],
)
async def test_serpapi_bad_query_or_row_fails_without_cancelling_sibling(
    bad_query, bad_row, error_type
):
    client = SerpApiClient(api_key=SERPAPI_TEST_KEY, engine="search_index")

    def respond(request):
        row = {"link": "https://example.com/ok", "title": "OK"}
        if request.url.params["q"] == bad_query:
            row |= bad_row
        return httpx.Response(200, json={"organic_results": [row]})

    _mock_serpapi_transport(client, respond)
    try:
        [[bad], [ordinary]] = await search_all(
            {"serpapi": client}, [bad_query, "normal query"], num_results=5
        )
    finally:
        await client.aclose()
    assert bad.results is None
    assert bad.error is not None
    assert bad.error["error_type"] == error_type
    assert SERPAPI_TEST_KEY not in bad.error["error_message"]
    assert (bad.queried_at is None) == (error_type == "invalid_query")
    assert ordinary.queried_at is not None
    assert ordinary.error is None
    assert ordinary.results == [SearchResult("https://example.com/ok", "OK")]


async def test_brave_maps_fields(monkeypatch):
    payload = {
        "web": {
            "results": [
                {
                    "url": "https://a",
                    "title": "A",
                    "description": "da",
                    "extra_snippets": ["one", "", "two"],
                    "page_age": "2026-06-30T00:00:00",
                },
                {"url": "https://b", "title": "B", "description": "db"},
                {"url": "https://c", "title": "C", "description": "dc", "extra_snippets": []},
                {"title": "no url"},
            ]
        }
    }
    c = BraveClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=30)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://c"]
    assert results[0].snippet == "one\ntwo"
    assert results[1].snippet == "db"
    assert results[2].snippet == "dc"
    assert results[0].published_date == "2026-06-30T00:00:00"
    assert calls["params"]["count"] == 20
    assert calls["params"]["text_decorations"] == "false"
    assert calls["headers"]["X-Subscription-Token"] == "k"


async def test_brave_llmcontext_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "grounding": {
            "generic": [
                {"url": "https://a", "title": "A", "snippets": ["one", "", "two"]},
                {"url": "https://b", "title": "", "snippets": []},
                {"title": "no url"},
            ],
            "map": [],
        },
        "sources": {
            "https://a": {
                "title": "A",
                "hostname": "a",
                "age": [
                    "Tuesday, June 30, 2026",
                    "2026-06-30",
                    "2 days ago",
                    "2026-06-30T09:15:00Z",
                ],
            },
            "https://b": {"age": None},
        },
    }
    c = BraveLlmContextClient(api_key="k", snippet_chars=2000)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].snippet == "one\ntwo"
    assert results[0].published_date == "2026-06-30T09:15:00Z"
    assert results[1].title is None
    assert results[1].snippet is None
    assert results[1].published_date is None
    assert calls["method"] == "POST"
    assert calls["url"] == "https://api.search.brave.com/res/v1/llm/context"
    assert calls["json"] == {
        "q": "hi",
        "country": "us",
        "search_lang": "en",
    }
    assert calls["headers"] == {"Accept": "application/json", "X-Subscription-Token": "k"}


@pytest.mark.parametrize(
    "age,expected",
    [
        (["Friday, August 14, 2026", "2026-08-14", "13 days ago"], "2026-08-14"),
        (["Friday, August 14, 2026", "13 days ago"], None),
        ([None, 20260814, "NOT A DATE", "12T34"], None),
    ],
)
async def test_brave_llmcontext_published_date_prefers_parseable_iso(monkeypatch, age, expected):
    payload = {
        "grounding": {"generic": [{"url": "https://a", "snippets": ["s"]}]},
        "sources": {"https://a": {"age": age}},
    }
    c = BraveLlmContextClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, _ = await c.search("hi")
    assert results[0].published_date == expected


@pytest.mark.parametrize("chars,expected", [(5, "one\nt"), (0, "one\ntwo")])
async def test_brave_llmcontext_clips_snippet(monkeypatch, chars, expected):
    c = BraveLlmContextClient(api_key="k", snippet_chars=chars)
    fake, _ = _canned(
        {"grounding": {"generic": [{"url": "https://a", "snippets": ["one", "two"]}]}}
    )
    monkeypatch.setattr(c, "_request_json", fake)
    results, _ = await c.search("hi")
    assert results[0].snippet == expected


async def test_brave_llmcontext_tolerates_malformed_payload(monkeypatch):
    payload = {
        "grounding": {"generic": [None, "junk", {"url": "https://a"}, 7]},
        "sources": "not a dict",
    }
    c = BraveLlmContextClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert err is None
    assert [r.url for r in results] == ["https://a"]
    assert results[0].published_date is None

    fake, _ = _canned("not a dict")
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert err is None
    assert results == []


async def test_parallel_maps_optional_publish_date(monkeypatch):
    payload = {
        "results": [
            {"url": "https://a", "publish_date": "2026-07-01"},
            {"url": "https://b", "publish_date": None},
            {"url": "https://c"},
        ]
    }
    client = ParallelClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(client, "_request_json", fake)

    results, err = await client.search("hi")
    assert err is None
    assert [r.published_date for r in results] == ["2026-07-01", None, None]


async def test_parallel_joins_excerpts_and_builds_body(monkeypatch):
    payload = {"results": [{"url": "https://a", "title": "A", "excerpts": ["one", "two"]}]}
    c = ParallelClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert results[0].snippet == "one\ntwo"
    assert calls["json"] == {
        "search_queries": ["hi"],
        "mode": "basic",
        "advanced_settings": {"max_results": 5},
    }
    assert calls["headers"] == {"x-api-key": "k"}


async def test_tavily_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {
                "url": "https://a",
                "title": "A",
                "content": "ca",
                "published_date": "2026-07-01",
                "score": 0.9,
            }
        ]
    }
    c = TavilyClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=25)
    assert err is None
    assert results[0].snippet == "ca"
    assert results[0].published_date == "2026-07-01"
    assert calls["json"] == {"query": "hi", "max_results": 20, "search_depth": "basic"}
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_linkup_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {"type": "image", "name": "pic", "url": "https://img", "content": ""},
            {"type": "text", "name": "A &amp; B", "url": "https://a", "content": "it&#x27;s ca"},
            {"type": "text", "name": "B", "url": "https://b", "content": "cb"},
            {"type": "text", "name": "no url", "content": "x"},
        ]
    }
    c = LinkupClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=1)
    assert err is None
    assert [r.url for r in results] == ["https://a"]
    assert results[0].title == "A & B"
    assert results[0].snippet == "it's ca"
    assert results[0].published_date is None
    assert calls["url"] == "https://api.linkup.so/v1/search"
    assert calls["json"] == {
        "q": "hi",
        "depth": "standard",
        "outputType": "searchResults",
        "maxResults": 1,
    }
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_firecrawl_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "success": True,
        "data": {
            "web": [
                {"url": "https://a", "title": "A", "description": "da", "position": 1},
                {"url": "https://b", "title": "B", "description": "db", "position": 2},
                {"title": "no url"},
            ]
        },
    }
    c = FirecrawlClient(api_key="k", snippet_chars=2000)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY, num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].title == "A"
    assert results[0].snippet == "da"
    assert calls["method"] == "POST"
    assert calls["url"] == "https://api.firecrawl.dev/v2/search"
    assert calls["json"] == {
        "query": "acme filing",
        "limit": 5,
        "sources": ["web"],
        "includeDomains": ["sec.gov"],
        "date": {"from": "2026-06-01", "to": "2026-06-30"},
        "highlights": {"maxCharacters": 2000},
    }
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_firecrawl_clamps_limit_highlights_and_query(monkeypatch):
    c = FirecrawlClient(api_key="k", snippet_chars=50)
    fake, calls = _canned({"success": True, "data": {"web": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("word " * 150, num_results=200)
    assert err is None
    assert results == []
    assert len(calls["json"]["query"]) <= 500
    assert calls["json"]["limit"] == 100
    assert calls["json"]["sources"] == ["web"]
    assert calls["json"]["highlights"] == {"maxCharacters": 100}
    assert "date" not in calls["json"]
    assert "includeDomains" not in calls["json"]


async def test_firecrawl_omits_highlights_when_uncapped_and_handles_edge_queries(monkeypatch):
    c = FirecrawlClient(api_key="k")
    fake, calls = _canned({"success": True, "data": {"web": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("site:sec.gov")
    assert err is None and results == []
    assert calls["json"] == {
        "query": "site:sec.gov",
        "limit": 10,
        "sources": ["web"],
        "includeDomains": ["sec.gov"],
    }

    called = False

    async def fail_send(*args, **kwargs):
        nonlocal called
        called = True
        return None, None

    monkeypatch.setattr(c, "_request_json", fail_send)
    results, err = await c.search("acme after:2026-07-01 before:2026-06-01")
    assert err is None and results == [] and not called


@pytest.mark.parametrize(
    "bad",
    [
        {"success": False, "error": "rate limit"},
        {"success": False},
        {"success": True, "data": {"web": "bad"}},
        {"success": True, "data": {"web": None}},
        {"success": True, "data": {"web": [{"url": ["https://example.com"]}]}},
    ],
)
async def test_firecrawl_rejects_unsuccessful_or_malformed_payload(monkeypatch, bad):
    c = FirecrawlClient(api_key="k")

    async def fake_send(method, url, **kwargs):
        return httpx.Response(200, json=bad), 12.0, None

    monkeypatch.setattr(c, "_send", fake_send)
    results, err = await c.search("hello")
    assert results is None and err is not None
    assert c.latencies_ms == []


async def test_firecrawl_merges_additional_results_and_enrichments(monkeypatch):
    payload = {
        "success": True,
        "data": {
            "web": [
                {"url": "https://w1", "title": "W1", "description": "dw1"},
                {"url": "https://w2", "title": "W2", "description": "dw2"},
                {"url": "https://w3", "title": "W3", "description": "dw3"},
            ],
            "additionalResults": [
                {
                    "type": "company",
                    "role": "enrichment",
                    "attachedToUrl": "https://w1",
                    "summary": "company fact",
                },
                {
                    "type": "stock",
                    "role": "enrichment",
                    "attachedToUrl": "https://w1",
                    "summary": "stock fact",
                },
                {"type": "paper", "url": "https://w3", "title": "Dup W3", "summary": "dup3"},
                {
                    "type": "paper",
                    "url": "https://w1?utm_source=feed",
                    "title": "UTM Dup W1",
                    "summary": "dup1",
                },
                {"type": "paper", "url": "https://p1", "title": "P1", "summary": "sp1"},
            ],
        },
    }
    c = FirecrawlClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("paper query", num_results=4)
    assert err is None
    assert [r.url for r in results] == ["https://w1", "https://w2", "https://w3", "https://p1"]
    assert results[0].snippet == "company fact\nstock fact\ndw1"
    assert results[2].title == "W3" and results[2].snippet == "dw3"
    assert results[3].title == "P1" and results[3].snippet == "sp1"

    results, err = await c.search("paper query", num_results=3)
    assert err is None
    assert [r.url for r in results] == ["https://w1", "https://w2", "https://w3"]


@pytest.mark.parametrize(
    ("additional", "expected_extra"),
    [
        (None, []),
        ("bad", []),
        ([None, "junk", {"url": ["https://p1"]}, {"title": "no url"}], []),
        ([{"url": "https://p1", "title": 3, "summary": {"bad": 1}}], ["https://p1"]),
        ([{"role": "enrichment", "attachedToUrl": ["https://w1"], "summary": "x"}], []),
    ],
)
async def test_firecrawl_keeps_web_results_when_additional_results_are_malformed(
    monkeypatch, additional, expected_extra
):
    payload = {
        "success": True,
        "data": {
            "web": [{"url": "https://w1", "title": "W1", "description": "dw1"}],
            "additionalResults": additional,
        },
    }
    c = FirecrawlClient(api_key="k")

    async def fake_send(method, url, **kwargs):
        return httpx.Response(200, json=payload), 12.0, None

    monkeypatch.setattr(c, "_send", fake_send)
    results, err = await c.search("hello")
    assert err is None
    assert [r.url for r in results] == ["https://w1", *expected_extra]
    assert results[0].snippet == "dw1"
    assert all(r.title is None and r.snippet is None for r in results[1:])


async def test_firecrawl_limits_additional_results_to_requested_sites(monkeypatch):
    payload = {
        "success": True,
        "data": {
            "web": [{"url": "https://sec.gov/w", "title": "W", "description": "d"}],
            "additionalResults": [
                {"url": "https://other.com/p"},
                {"url": "https://notsec.gov/p"},
                {"url": "https://sec.gov.evil.com/p"},
                {"url": "https://data.sec.gov/p"},
                {"url": "https://www.sec.gov/p"},
            ],
        },
    }
    c = FirecrawlClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("acme filing site:sec.gov")
    assert err is None
    assert [r.url for r in results] == [
        "https://sec.gov/w",
        "https://data.sec.gov/p",
        "https://www.sec.gov/p",
    ]


async def test_firecrawl_enrichment_survives_the_snippet_cap(monkeypatch):
    payload = {
        "success": True,
        "data": {
            "web": [{"url": "https://w1", "title": "W1", "description": "x" * 2000}],
            "additionalResults": [
                {"role": "enrichment", "attachedToUrl": "https://w1", "summary": "FACT"}
            ],
        },
    }
    c = FirecrawlClient(api_key="k", snippet_chars=2000)
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hello")
    assert err is None
    assert "FACT" in search_base.capped_snippet(results[0], 2000)


@pytest.mark.parametrize(
    ("query", "sent_text", "sent_domains"),
    [
        ('jaguar -"used car"', 'jaguar -"used car"', None),
        ('intitle:"annual report" acme', 'intitle:"annual report" acme', None),
        ('foo ("bar baz") qux', 'foo ("bar baz") qux', None),
        ('-intitle:"used car" site:a.com', '-intitle:"used car"', ["a.com"]),
        ('27" monitor site:bestbuy.com 32" curved', '27" monitor 32" curved', ["bestbuy.com"]),
        ('"open phrase site:a.com', '"open phrase', ["a.com"]),
        ("site:gov climate report", "site:gov climate report", None),
        ("climate site:*.gov", "climate site:*.gov", None),
        ("filings site:sec.gov, 10-K", "filings site:sec.gov, 10-K", None),
        ("filings site:localhost site:sec.gov", "filings site:localhost", ["sec.gov"]),
    ],
)
async def test_firecrawl_sends_quotes_and_unmapped_sites_unchanged(
    monkeypatch, query, sent_text, sent_domains
):
    c = FirecrawlClient(api_key="k")
    fake, calls = _canned({"success": True, "data": {"web": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(query)
    assert err is None and results == []
    assert calls["json"]["query"] == sent_text
    assert calls["json"].get("includeDomains") == sent_domains


async def test_firecrawl_normalizes_domains_validates_empty_queries_and_preserves_ctor(monkeypatch):
    c = FirecrawlClient(
        api_key="k",
        snippet_chars=2000,
        base_url="http://localhost:3002/",
        max_concurrency=2,
    )
    assert c.base_url == "http://localhost:3002"
    fake, calls = _canned({"success": True, "data": {"web": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("filings site:https://sec.gov:443/Archives site:bücher.example")
    assert err is None and results == []
    assert calls["json"]["includeDomains"] == ["sec.gov", "xn--bcher-kva.example"]

    quoted_query = '"configure site:localhost locally"'
    results, err = await c.search(quoted_query)
    assert err is None and results == []
    assert calls["json"]["query"] == quoted_query
    assert "includeDomains" not in calls["json"]

    mixed_query = '"compare site:localhost with site:example.org locally" site:sec.gov'
    results, err = await c.search(mixed_query)
    assert err is None and results == []
    assert calls["json"]["query"] == '"compare site:localhost with site:example.org locally"'
    assert calls["json"]["includeDomains"] == ["sec.gov"]

    for bad_query in ("after:2026-06-01", "   "):
        results, err = await c.search(bad_query)
        assert results is None
        assert err is not None and err["error_type"] == "invalid_query"


async def test_firecrawl_enrichments_match_exact_url_and_web_dups_stay_intact(monkeypatch):
    web_rows = [
        {"url": "https://example.org/report", "title": "Default", "description": "d0"},
        {
            "url": "https://example.org/report?utm_source=feed",
            "title": "UTM",
            "description": "d1",
        },
        {"url": "https://example.org:8443/report", "title": "Port", "description": "d2"},
    ]
    base_payload = {"success": True, "data": {"web": web_rows}}
    with_dup_supp = {
        "success": True,
        "data": {
            "web": web_rows,
            "additionalResults": [
                {
                    "type": "company",
                    "role": "enrichment",
                    "attachedToUrl": "https://example.org:8443/report",
                    "summary": "port-only fact",
                },
                {
                    "type": "paper",
                    "url": "https://example.org/report",
                    "title": "Dup",
                    "summary": "dup",
                },
            ],
        },
    }
    c = FirecrawlClient(api_key="k")
    fake_base, _ = _canned(base_payload)
    monkeypatch.setattr(c, "_request_json", fake_base)
    base_results, err = await c.search("report", num_results=3)
    assert err is None

    fake_supp, _ = _canned(with_dup_supp)
    monkeypatch.setattr(c, "_request_json", fake_supp)
    supp_results, err = await c.search("report", num_results=3)
    assert err is None

    assert [r.url for r in supp_results] == [r.url for r in base_results]
    assert supp_results[0].snippet == "d0"
    assert supp_results[2].snippet == "port-only fact\nd2"


async def test_firecrawl_factory_forwards_snippet_chars_to_highlights(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fk")
    clients = build_search_clients(["firecrawl"], snippet_chars=1234)
    client = clients["firecrawl"]
    assert isinstance(client, FirecrawlClient)
    fake, calls = _canned({"success": True, "data": {"web": []}})
    monkeypatch.setattr(client, "_request_json", fake)

    results, err = await client.search("factory budget check")
    assert err is None and results == []
    assert calls["json"]["highlights"] == {"maxCharacters": 1234}


async def test_kagi_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "meta": {"trace": "t-1"},
        "data": {
            "search": [
                {
                    "url": "https://a",
                    "title": "A &amp; Co",
                    "snippet": "<strong>sa</strong> text",
                    "time": "2026-07-01T00:00:00Z",
                },
                {"url": "https://b", "title": "", "snippet": ""},
                {"title": "no url"},
            ],
            "news": [
                {"url": "https://a", "title": "dup"},
                {"url": "https://n", "title": "N", "snippet": "sn"},
            ],
            "related_search": [{"url": "https://skip", "title": "skipped"}],
        },
    }
    c = KagiClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY, num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://n"]
    assert results[0].title == "A & Co"
    assert results[0].snippet == "sa text"
    assert results[0].published_date == "2026-07-01T00:00:00Z"
    assert results[1].title is None
    assert results[1].snippet is None
    assert calls["method"] == "POST"
    assert calls["url"] == "https://kagi.com/api/v1/search"
    assert calls["json"] == {
        "query": "acme filing",
        "limit": 5,
        "lens": {"sites_included": ["sec.gov"]},
        "filters": {"after": "2026-06-01", "before": "2026-06-30"},
    }
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_kagi_truncates_and_tolerates_null_data(monkeypatch):
    c = KagiClient(api_key="k")
    fake, calls = _canned({"meta": {}, "data": None})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=2000)
    assert err is None
    assert results == []
    assert calls["json"] == {"query": "hi", "limit": 1024}


async def test_jina_maps_fields_and_builds_request(monkeypatch):
    payload = {
        "code": 200,
        "data": [
            {
                "title": "A",
                "url": "https://a",
                "description": "da",
                "date": "Aug 19, 2026",
                "publishedTime": "Wed, 19 Aug 2026 18:00:38 GMT",
                "content": "page text " * 10,
            },
            {"title": "B", "url": "https://b", "description": "db", "date": "2 hours ago"},
            {"title": "", "url": "https://c", "description": "", "content": ""},
            {"title": "no url"},
            "junk",
        ],
    }
    c = JinaClient(api_key="k", snippet_chars=20)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY, num_results=50)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://c"]
    assert results[0].title == "A"
    assert results[0].snippet == "page text page text "
    assert results[0].published_date == "Wed, 19 Aug 2026 18:00:38 GMT"
    assert results[1].snippet == "db"
    assert results[1].published_date == "2 hours ago"
    assert results[2].title is None
    assert results[2].snippet is None
    assert results[2].published_date is None
    assert calls["method"] == "GET"
    assert calls["url"] == "https://s.jina.ai/"
    assert calls["params"] == {"q": OPS_QUERY, "num": 20}
    assert calls["headers"] == {"Authorization": "Bearer k", "Accept": "application/json"}


async def test_jina_uncapped_keeps_full_content(monkeypatch):
    c = JinaClient(api_key="k")
    fake, _ = _canned({"data": [{"url": "https://a", "content": "x" * 5000}]})
    monkeypatch.setattr(c, "_request_json", fake)

    results, _ = await c.search("hi")
    assert len(results[0].snippet) == 5000


async def test_jina_tolerates_null_data(monkeypatch):
    c = JinaClient(api_key="k")
    fake, _ = _canned({"data": None, "code": 400})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi")
    assert err is None
    assert results == []


async def test_context_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {"url": "https://a", "title": "A", "description": "da", "relevance": "high"},
            {"url": "https://b", "title": "", "description": ""},
            {"title": "no url"},
            "junk",
        ],
        "query": "acme filing",
    }
    c = ContextDevClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY, num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].title == "A"
    assert results[0].snippet == "da"
    assert results[1].title is None
    assert results[1].snippet is None
    assert calls["method"] == "POST"
    assert calls["url"] == "https://api.context.dev/v1/web/search"
    assert calls["json"] == {
        "query": "acme filing",
        "numResults": 10,
        "country": "us",
        "queryFanout": False,
        "includeDomains": ["sec.gov"],
    }
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_context_requests_descriptions_up_to_snippet_chars(monkeypatch):
    c = ContextDevClient(api_key="k", description_chars=2000)
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search("acme filing")
    assert calls["json"]["descriptionMaxCharacters"] == 2000


async def test_context_clamps_num_results_and_clips_query(monkeypatch):
    c = ContextDevClient(api_key="k")
    fake, calls = _canned({"results": None})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=200)
    assert err is None
    assert results == []
    assert calls["json"]["numResults"] == 100
    assert "includeDomains" not in calls["json"]
    assert "freshness" not in calls["json"]

    long_query = " ".join(f"word{i}" for i in range(100))
    await c.search(long_query)
    sent = calls["json"]["query"]
    assert len(sent) <= 500
    assert long_query.startswith(sent)
    assert not sent.endswith(" ")


async def test_context_maps_recent_after_to_freshness(monkeypatch):
    c = ContextDevClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    after = (datetime.now(UTC).date() - timedelta(days=3)).isoformat()
    await c.search(f"hello after:{after}")
    assert calls["json"]["freshness"] == "last_week"
    assert "includeDomains" not in calls["json"]


@pytest.mark.parametrize(
    "now, after, expected",
    [
        (datetime(2026, 9, 17, 15, 30, tzinfo=UTC), "2026-09-18", None),
        (datetime(2026, 9, 17, 15, 30, tzinfo=UTC), "2026-09-17", "last_24_hours"),
        (datetime(2026, 9, 17, 15, 30, tzinfo=UTC), "2026-09-16", "last_week"),
        (datetime(2026, 9, 17, 0, 0, tzinfo=UTC), "2026-09-16", "last_24_hours"),
        (datetime(2026, 9, 17, 0, 0, 1, tzinfo=UTC), "2026-09-16", "last_week"),
        (datetime(2026, 9, 17, 0, 0, tzinfo=UTC), "2026-09-10", "last_week"),
        (datetime(2026, 9, 17, 0, 0, 1, tzinfo=UTC), "2026-09-10", "last_month"),
        (datetime(2026, 9, 17, 0, 0, tzinfo=UTC), "2026-08-17", "last_month"),
        (datetime(2026, 9, 17, 0, 0, 1, tzinfo=UTC), "2026-08-17", "last_year"),
        (datetime(2026, 9, 17, 0, 0, tzinfo=UTC), "2025-09-16", "last_year"),
        (datetime(2026, 9, 17, 0, 0, 1, tzinfo=UTC), "2025-09-16", None),
    ],
)
def test_context_freshness_covers_after_midnight(now, after, expected):
    assert _freshness(parse_ops(f"hello after:{after}"), now=now) == expected


async def test_context_omits_freshness_for_future_after(monkeypatch):
    c = ContextDevClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    after = (datetime.now(UTC).date() + timedelta(days=1)).isoformat()
    await c.search(f"hello after:{after}")
    assert "freshness" not in calls["json"]


@pytest.mark.parametrize(
    ("client_cls", "engine", "url"),
    [
        (OctenClient, "octen", "https://api.octen.ai/search"),
        (OctenPremierClient, "octen-premier", "https://api.octen.ai/search-premier"),
    ],
)
async def test_octen_maps_fields_and_builds_body(monkeypatch, client_cls, engine, url):
    payload = {
        "data": {
            "query": "hi",
            "results": [
                {
                    "url": "https://a",
                    "title": "A",
                    "highlight": "ha",
                    "time_published": "2026-07-01T00:00:00Z",
                },
                {"url": "https://b", "title": "", "highlight": "", "time_published": ""},
                {"title": "no url"},
            ],
        },
        "code": 0,
        "msg": "success",
    }
    c = client_cls(api_key="k")
    assert c.engine == engine
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].snippet == "ha"
    assert results[0].published_date == "2026-07-01T00:00:00Z"
    assert results[1].title is None
    assert results[1].snippet is None
    assert results[1].published_date is None
    assert calls["url"] == url
    assert calls["json"] == {
        "query": "hi",
        "count": 5,
        "highlight": {"enable": True, "max_tokens": 512},
        "language": ["en"],
        "safesearch": "off",
    }
    assert calls["headers"] == {"X-Api-Key": "k"}


async def test_ceramic_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "requestId": "req-1",
        "result": {
            "results": [
                {"url": "https://a", "title": "A", "description": "da"},
                {"url": "https://b", "title": "", "description": ""},
                {"title": "no url"},
            ],
            "searchMetadata": {"executionTime": 0.1},
            "totalResults": 3,
        },
    }
    c = CeramicClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].snippet == "da"
    assert results[1].title is None
    assert results[1].snippet is None
    assert calls["url"] == "https://api.ceramic.ai/search"
    assert calls["json"] == {"query": "hi"}
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_deepseek_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {
                "url": "https://a",
                "title": "A",
                "snippet": "short",
                "summary": "long",
                "date": "2026-06-01T00:00:00+00:00",
            },
            {"url": "https://b", "title": "", "snippet": "only short", "summary": "", "date": None},
            {"url": "https://c", "title": "C", "snippet": "", "summary": ""},
            {"title": "no url"},
        ]
    }
    c = DeepSeekClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://c"]
    assert results[0].snippet == "long"
    assert results[0].published_date == "2026-06-01T00:00:00+00:00"
    assert results[1].title is None
    assert results[1].snippet == "only short"
    assert results[1].published_date is None
    assert results[2].snippet is None
    assert calls["url"] == "https://api.deepseek.com/v1/tools/search"
    assert calls["json"] == {"query": "hi lang:en", "count": 5, "need_content": False}
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_deepseek_clips_query_and_keeps_operators(monkeypatch):
    c = DeepSeekClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search(
        " ".join(f"word{i}" for i in range(2000)) + " site:sec.gov site:x.com after:2026-06-01"
    )
    q = calls["json"]["query"]
    assert 9_900 < len(q) <= 10_000
    assert q.startswith("word0 word1 ")
    assert q.endswith(" site:sec.gov OR site:x.com lang:en after:2026-06-01")

    await c.search("hi", num_results=80)
    assert calls["json"]["count"] == 50


async def test_deepseek_tolerates_null_results(monkeypatch):
    c = DeepSeekClient(api_key="k")
    fake, _ = _canned({"results": None})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi") == ([], None)


async def test_seltz_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "documents": [
            {
                "url": "https://a",
                "content": "# Title A\\.\n\nBody 1\\.5 \\[x\\]",
                "published_date": "2026-09-03T20:26:00Z",
            },
            {"url": "https://b", "content": "no heading"},
            {"url": "https://c"},
            {"content": "no url"},
        ]
    }
    c = SeltzClient(api_key="k", snippet_chars=500)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(
        "hi site:sec.gov after:2026-06-01 before:2026-06-30", num_results=5
    )
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://c"]
    assert results[0].title == "Title A."
    assert results[0].snippet == "Body 1.5 [x]"
    assert results[0].published_date == "2026-09-03T20:26:00Z"
    assert results[1].title is None
    assert results[1].snippet == "no heading"
    assert results[2].snippet is None
    assert calls["url"] == "https://api.seltz.ai/v1/search"
    assert calls["json"] == {
        "query": "hi",
        "max_results": 5,
        "fields": {"content": {"max_characters_per_result": 500}},
        "include_domains": ["sec.gov"],
        "from_date": "2026-06-01",
        "to_date": "2026-06-30",
    }
    assert calls["headers"] == {"x-api-key": "k"}


async def test_seltz_tolerates_null_documents(monkeypatch):
    c = SeltzClient(api_key="k")
    fake, calls = _canned({"documents": None})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi") == ([], None)
    assert calls["json"]["fields"] == {"content": True}

    c.snippet_chars = 50
    await c.search("hi")
    assert calls["json"]["fields"] == {"content": {"max_characters_per_result": 100}}


async def test_yep_maps_projected_fields_and_query_filters(monkeypatch):
    c = YepClient(api_key="k")
    fake, calls = _canned(
        {
            "results": [
                {
                    "rank": 1,
                    "fields": {
                        "url": "https://a",
                        "title": "A",
                        "highlights": ["one", "", "two"],
                        "publish_time": "2026-06-18",
                    },
                },
                {"rank": 2, "fields": {"url": "https://b", "description": "B", "highlights": None}},
                {"rank": 3, "fields": {"title": "no URL"}},
            ]
        }
    )
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY + " site:www.sec.gov site:example.co.uk", num_results=5)
    assert err is None
    assert results == [
        SearchResult(url="https://a", title="A", snippet="one\ntwo", published_date="2026-06-18"),
        SearchResult(url="https://b", snippet="B"),
    ]
    assert calls["method"] == "POST"
    assert calls["url"] == "https://platform.yep.com/api/v1/search"
    assert calls["headers"] == {"Authorization": "Bearer k"}
    assert calls["json"] == {
        "query": "acme filing site:sec.gov site:www.sec.gov site:example.co.uk",
        "limit": 5,
        "lang": "en",
        "select": ["url", "title", "description", "highlights", "publish_time"],
        "filter": '(@publish_time >= "2026-06-01" AND @publish_time <= "2026-06-30")',
    }


@pytest.mark.parametrize(
    "query,native_query,expected_filter",
    [
        ("site:sec.gov", "site:sec.gov", None),
        ("quantum physics site:xn--a.example.org", "quantum physics site:xn--a.example.org", None),
        ("SITE:Docs.SEC.gov/edgar  filing", "SITE:Docs.SEC.gov/edgar  filing", None),
        ("filing after:yesterday", "filing after:yesterday", None),
        (
            '"issued after:2024-01-01 in print" AFTER:2026-06-01',
            '"issued after:2024-01-01 in print"',
            '@publish_time >= "2026-06-01"',
        ),
        (
            "site:sec.gov after:2026-06-01 site:nasa.gov",
            "site:sec.gov site:nasa.gov",
            '@publish_time >= "2026-06-01"',
        ),
        (
            'before:2026-06-30 "acme  filing" site:bad_label.sec.gov',
            '"acme  filing" site:bad_label.sec.gov',
            '@publish_time <= "2026-06-30"',
        ),
    ],
)
async def test_yep_sends_native_query_and_translates_dates(
    monkeypatch, query, native_query, expected_filter
):
    c = YepClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search(query) == ([], None)
    assert calls["json"]["query"] == native_query
    assert calls["json"].get("filter") == expected_filter


@pytest.mark.parametrize(
    "query",
    [
        " ".join(
            [f"site:{letter}.{tld}" for tld in ("de", "fr") for letter in ascii_lowercase][:51]
        ),
        " ".join(f"site:docs.d{i:02d}.com" for i in range(1, 31)),
        "x" * 513,
    ],
    ids=["51-domains", "long-site-query", "long-text"],
)
async def test_yep_propagates_service_rejections(monkeypatch, query):
    c = YepClient(api_key="k")
    refusal = {"reason": "malformed_request", "validation": {"issues": [{"path": "/query"}]}}

    def respond(request):
        assert json.loads(request.content)["query"] == query
        return httpx.Response(400, json=refusal)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(c, "_http", lambda: http)
        results, err = await c.search(query)
    assert results is None
    assert err["error_type"] == "http_error"
    status, body = err["error_message"].split(": ", 1)
    assert status == "400"
    assert json.loads(body) == refusal


@pytest.mark.parametrize("query", [" ", "after:2026-06-01 before:2026-06-30"])
async def test_yep_rejects_queries_without_search_text(monkeypatch, query):
    c = YepClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search(query)
    assert results is None
    assert err["error_type"] == "invalid_query"
    assert calls == {}


async def test_yep_request_limits_and_empty_results(monkeypatch):
    c = YepClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi", num_results=0) == ([], None)
    assert await c.search("hi", num_results=-1) == ([], None)
    assert calls == {}
    assert await c.search("hi", num_results=200) == ([], None)
    assert calls["json"]["limit"] == 50


async def test_yep_drops_mistyped_fields(monkeypatch):
    c = YepClient(api_key="k")
    fake, _ = _canned(
        {
            "results": [
                {"fields": {"url": 123, "title": "numeric URL"}},
                {"fields": {"url": None}},
                {
                    "fields": {
                        "url": "https://a",
                        "title": [],
                        "description": {"x": 1},
                        "publish_time": 20260618,
                    }
                },
            ]
        }
    )
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi") == ([SearchResult(url="https://a")], None)


@pytest.mark.parametrize("payload", [None, {}, {"results": None}, {"results": {}}])
async def test_yep_reports_malformed_responses(monkeypatch, payload):
    c = YepClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert results is None
    assert err["error_type"] == "bad_response"


async def test_webiq_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "webResults": [
            {
                "url": "https://a",
                "title": "Title A",
                "content": "Body A",
                "lastUpdatedAt": "2026-11-18T19:00:00.0000000Z",
                "crawledAt": "2026-11-19T11:06:00.0000000Z",
            },
            {"url": "https://b", "title": "", "content": ""},
            {"title": "no url"},
        ]
    }
    c = WebIqClient(api_key="k", snippet_chars=500)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(
        "hi site:sec.gov site:nasdaq.com after:2026-06-01 before:2026-06-30", num_results=5
    )
    assert err is None
    assert results == [
        SearchResult(
            url="https://a",
            title="Title A",
            snippet="Body A",
            published_date="2026-11-18T19:00:00.0000000Z",
        ),
        SearchResult(url="https://b"),
    ]
    assert calls["url"] == "https://api.microsoft.ai/v3/search/web"
    assert calls["json"] == {
        "query": "hi site:sec.gov OR site:nasdaq.com after:2026-06-01 before:2026-06-30",
        "maxResults": 5,
        "language": "en",
        "region": "US",
        "contentFormat": "passage",
        "maxLength": 500,
        "safeSearch": "off",
    }
    assert calls["headers"] == {"x-apikey": "k"}


async def test_webiq_clamps_limits_and_tolerates_null_results(monkeypatch):
    c = WebIqClient(api_key="k")
    fake, calls = _canned({"webResults": None})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("w " * 600, num_results=80) == ([], None)
    assert calls["json"]["maxResults"] == 50
    assert len(calls["json"]["query"]) <= 1000


@pytest.mark.parametrize("chars,expected", [(-1, 3000), (0, 3000), (500, 500), (5000, 3000)])
async def test_webiq_clamps_snippet_chars(monkeypatch, chars, expected):
    c = WebIqClient(api_key="k", snippet_chars=chars)
    fake, calls = _canned({"webResults": []})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert calls["json"]["maxLength"] == expected


async def test_epochal_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "request_id": "r",
        "results": [
            {
                "url": "https://a",
                "title": "Title A",
                "snippet": "Body A",
                "published_at": "2026-12-02T21:30:00Z",
                "domain": "a",
                "language": "en",
                "entity": None,
            },
            {"url": "https://b", "title": "", "snippet": "", "published_at": None},
            {"title": "no url"},
            "not a dict",
        ],
    }
    c = EpochalClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(
        "hi site:sec.gov site:nasdaq.com after:2026-06-01 before:2026-06-30", num_results=5
    )
    assert err is None
    assert results == [
        SearchResult(
            url="https://a",
            title="Title A",
            snippet="Body A",
            published_date="2026-12-02T21:30:00Z",
        ),
        SearchResult(url="https://b"),
    ]
    assert calls["method"] == "POST"
    assert calls["url"] == "https://api.epochal.com/v1/search"
    assert calls["json"] == {
        "query": "hi",
        "num_results": 5,
        "domains": ["sec.gov", "nasdaq.com"],
        "published_after": "2026-06-01T00:00:00Z",
        "published_before": "2026-07-01T00:00:00Z",
    }
    assert calls["headers"] == {"x-api-key": "k"}


async def test_epochal_clamps_limits(monkeypatch):
    c = EpochalClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("w " * 600, num_results=80) == ([], None)
    assert calls["json"]["num_results"] == 20
    assert len(calls["json"]["query"]) <= 1000
    assert set(calls["json"]) == {"query", "num_results"}


async def test_epochal_omits_published_before_at_max_date(monkeypatch):
    c = EpochalClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("filings before:9999-12-31") == ([], None)
    assert calls["json"] == {"query": "filings", "num_results": 10}


@pytest.mark.parametrize("payload", [{}, {"results": None}, {"results": {}}, []])
async def test_epochal_reports_malformed_results(monkeypatch, payload):
    c = EpochalClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert results is None
    assert err is not None
    assert err["error_type"] == "bad_json"
    assert err["error_message"]


async def test_sofya_maps_fields_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {
                "url": "https://sec.gov/filing/1",
                "title": "Acme 10-K",
                "content": "Full snippet content for Acme 10-K.",
                "description": "Short description",
                "published_date": "2026-06-15",
            },
            {
                "url": "https://sec.gov/filing/2",
                "title": "Acme 8-K",
                "content": "",
                "description": "Fallback description text",
                "published_date": None,
            },
            {
                "url": "https://sec.gov/filing/3",
                "title": "",
                "content": "   ",
                "description": "",
                "published_date": "",
            },
            {"title": "no url", "content": "ignored"},
            "not a dict",
        ]
    }
    c = SofyaClient(api_key="k", snippet_chars=20)
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search(OPS_QUERY, num_results=5)
    assert err is None
    assert results == [
        SearchResult(
            url="https://sec.gov/filing/1",
            title="Acme 10-K",
            snippet="Full snippet content",
            published_date="2026-06-15",
        ),
        SearchResult(
            url="https://sec.gov/filing/2",
            title="Acme 8-K",
            snippet="Fallback description",
            published_date=None,
        ),
        SearchResult(url="https://sec.gov/filing/3"),
    ]
    assert calls["method"] == "POST"
    assert calls["url"] == "https://sofya.co/v1/search"
    assert calls["json"] == {
        "query": "acme filing",
        "max_results": 5,
        "search_depth": "snippets",
        "topic": "general",
        "freshness": "2026-06-01:2026-06-30",
        "include_domains": ["sec.gov"],
    }
    assert calls["headers"] == {
        "Authorization": "Bearer k",
        "Content-Type": "application/json",
    }


async def test_sofya_clamps_limits_and_clips_utf8(monkeypatch):
    c = SofyaClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi", num_results=0) == ([], None)
    assert await c.search("hi", num_results=-1) == ([], None)
    assert calls == {}

    assert await c.search("word " * 600, num_results=80) == ([], None)
    assert calls["json"]["max_results"] == 20
    assert len(calls["json"]["query"]) <= search_sofya.MAX_QUERY_CHARS
    assert calls["json"]["query"].endswith("word")

    assert len(search_sofya.clip_query("ab " + "x" * 2500)) == search_sofya.MAX_QUERY_CHARS
    utf8_clipped = search_sofya.clip_query("日本語\U0001f680" * 1000)
    assert len(utf8_clipped) == search_sofya.MAX_QUERY_CHARS
    assert utf8_clipped.encode("utf-8").decode("utf-8") == utf8_clipped


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("sec.gov", "sec.gov"),
        ("HTTPS://WWW.SEC.GOV:443/filings?x=1#top", "sec.gov"),
        ("*.arxiv.org", "arxiv.org"),
        ("user@docs.python.org:8443/3/", "docs.python.org"),
        ("www.", ""),
        ("localhost", ""),
        ("bad..host", ""),
        ("bücher.de", "xn--bcher-kva.de"),
        ("WWW.BÜCHER.de/katalog", "xn--bcher-kva.de"),
        ("faß.de", "xn--fa-hia.de"),
        ("xn--fa-hia.de", "xn--fa-hia.de"),
        ("xn--bcher-kva.de", "xn--bcher-kva.de"),
        ("a" * 64 + ".example.org", ""),
        (
            ".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 61]),
            ".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 61]),
        ),
        (".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 62]), ""),
    ],
)
def test_sofya_normalize_domain(raw, expected):
    assert search_sofya.normalize_domain(raw) == expected


async def test_sofya_site_normalization_dedupes_and_caps_at_ten(monkeypatch):
    c = SofyaClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    sites = " ".join(
        [
            "site:https://WWW.d0.com:443/a",
            "site:d0.com",
            *(f"site:d{i}.org" for i in range(1, 13)),
        ]
    )
    assert await c.search(f"earnings {sites} -site:spam.example") == ([], None)
    assert calls["json"]["query"] == "earnings"
    assert calls["json"]["exclude_domains"] == ["spam.example"]
    assert len(calls["json"]["include_domains"]) == search_sofya.MAX_DOMAINS
    assert calls["json"]["include_domains"] == ["d0.com", *(f"d{i}.org" for i in range(1, 10))]


async def test_sofya_site_only_query_and_empty_query_rejection(monkeypatch):
    c = SofyaClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    assert await c.search("site:sec.gov") == ([], None)
    assert calls["json"]["query"] == "site:sec.gov"
    assert calls["json"]["include_domains"] == ["sec.gov"]

    calls.clear()
    too_long = ".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 62])
    for bad_q in (
        " ",
        "after:2026-06-01 before:2026-06-30",
        f"site:{too_long}",
        f"filings site:{too_long}",
        f"filings site:{too_long} site:sec.gov",
        "filings site:bad..host",
        "filings site:https://user:password@intranet/private",
        "filings SITE:localhost site:sec.gov",
        "filings -site:https://user:password@intranet/private",
        "-site:spam.example",
    ):
        results, err = await c.search(bad_q)
        assert results is None
        assert err is not None and err["error_type"] == "invalid_query"
    assert calls == {}

    assert await c.search("books site:bücher.de site:xn--bcher-kva.de") == ([], None)
    assert calls["json"]["query"] == "books"
    assert calls["json"]["include_domains"] == ["xn--bcher-kva.de"]


async def test_sofya_site_only_query_uses_the_normalized_hostname(monkeypatch):
    c = SofyaClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("site:https://user:password@docs.example.org/private") == ([], None)
    assert calls["json"]["query"] == "site:docs.example.org"
    assert calls["json"]["include_domains"] == ["docs.example.org"]
    assert "password" not in json.dumps(calls["json"])

    calls.clear()
    query = "filings -site:https://user:password@docs.example.org/private -SITE:WWW.spam.example"
    assert await c.search(query) == ([], None)
    assert calls["json"]["query"] == "filings"
    assert calls["json"]["exclude_domains"] == ["docs.example.org", "spam.example"]
    assert "include_domains" not in calls["json"]
    assert "password" not in json.dumps(calls["json"])


@pytest.mark.parametrize(
    "query",
    [
        "earnings after:2099-01-01",
        "earnings after:2099-01-01 before:2099-02-01",
        "earnings after:2026-07-01 before:2026-06-01",
    ],
)
async def test_sofya_window_that_holds_no_day_is_an_empty_result(monkeypatch, query):
    c = SofyaClient(api_key="k")
    fake, calls = _canned({"results": [{"url": "https://a"}]})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search(query) == ([], None)
    assert calls == {}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("q", None),
        ("q after:2026-06-01 before:2026-06-30", "2026-06-01:2026-06-30"),
        ("q after:2026-06-01", "2026-06-01:2026-12-11"),
        ("q after:2026-12-11", "2026-12-11:2026-12-11"),
        ("q before:2026-06-30", "2000-01-01:2026-06-30"),
        ("q after:1995-05-01 before:2026-06-30", "2000-01-01:2026-06-30"),
        ("q before:2026-12-11", "2000-01-01:2026-12-11"),
        ("q before:9999-12-31", "2000-01-01:2026-12-11"),
        ("q after:2026-06-01 before:9999-12-31", "2026-06-01:2026-12-11"),
        ("q before:1999-12-31", None),
    ],
)
def test_sofya_freshness_date_ranges(query, expected):
    today = date(2026, 12, 11)
    ops = parse_ops(query)
    fresh = search_sofya.sofya_freshness(ops, today)
    assert fresh == expected
    body = search_sofya.build_sofya_search_payload(
        ops.text, include=[], exclude=[], freshness=fresh, num_results=10
    )
    assert body.get("freshness") == expected
    assert body["search_depth"] == "snippets"


async def test_sofya_drops_mistyped_fields(monkeypatch):
    c = SofyaClient(api_key="k")
    fake, _ = _canned(
        {
            "results": [
                {"url": 123, "title": "numeric URL"},
                {"url": "   "},
                {"url": "https://a", "title": 1, "content": ["bad"], "published_date": 2},
                "junk",
            ]
        }
    )
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("hi") == ([SearchResult(url="https://a")], None)


@pytest.mark.parametrize("payload", [None, {}, {"results": None}, {"results": {}}, []])
async def test_sofya_reports_malformed_results_without_a_latency_sample(monkeypatch, payload):
    c = SofyaClient(api_key="k")
    c.min_interval_s = 0.0
    monkeypatch.setattr(c, "_http", lambda: _SeqHttp([_Resp(200, payload)]))
    results, err = await c.search("hi")
    assert results is None
    assert err is not None
    assert err["error_type"] == "bad_json"
    assert err["error_message"]
    assert c.latencies_ms == []


async def test_sofya_valid_empty_list_counts_as_a_search(monkeypatch):
    c = SofyaClient(api_key="k")
    c.min_interval_s = 0.0
    monkeypatch.setattr(c, "_http", lambda: _SeqHttp([_Resp(200, {"results": []})]))
    assert await c.search("hi") == ([], None)
    assert len(c.latencies_ms) == 1


async def test_sofya_rate_limit_and_429_retry_after(monkeypatch):
    assert SofyaClient.min_interval_s >= 1 / 30
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("needle.shared.retry.asyncio.sleep", fake_sleep)
    http = _SeqHttp(
        [
            _Resp(429, headers={"retry-after": "2"}),
            _Resp(200, {"results": [{"url": "https://sofya.co/ok", "content": "ok"}]}),
        ]
    )
    c = SofyaClient(api_key="k")
    c.min_interval_s = 0.0
    c.retry_base_s = 0.0
    monkeypatch.setattr(c, "_http", lambda: http)
    results, err = await c.search("hello", num_results=5)
    assert err is None
    assert results == [SearchResult(url="https://sofya.co/ok", snippet="ok")]
    assert http.requests == 2
    assert len(slept) == 1 and 2.0 <= slept[0] <= 2.5


async def test_tinyfish_maps_fields_and_builds_params(monkeypatch):
    payload = {
        "results": [
            {"url": "https://a", "title": "A", "snippet": "sa", "date": "Jun 9, 2026"},
            {"url": "https://b", "title": "", "snippet": ""},
            {"title": "no url"},
        ]
    }
    c = TinyFishClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].snippet == "sa"
    assert results[0].published_date == "Jun 9, 2026"
    assert results[1].title is None
    assert results[1].snippet is None
    assert results[1].published_date is None
    assert calls["method"] == "GET"
    assert calls["url"] == "https://api.search.tinyfish.ai"
    assert calls["params"] == {"query": "hi"}
    assert calls["headers"] == {"X-API-Key": "k"}


async def test_tinyfish_clips_query_chars(monkeypatch):
    c = TinyFishClient(api_key="k")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    long_query = " ".join(f"word{i}" for i in range(400))
    await c.search(long_query)
    sent = calls["params"]["query"]
    assert len(sent) <= 2000
    assert long_query.startswith(sent)
    assert not sent.endswith(" ")

    await c.search("hi")
    assert calls["params"] == {"query": "hi"}


async def test_octen_clips_query_chars(monkeypatch):
    c = OctenClient(api_key="k")
    fake, calls = _canned({"data": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    long_query = " ".join(f"word{i}" for i in range(100))
    await c.search(long_query)
    sent = calls["json"]["query"]
    assert len(sent) <= 500
    assert long_query.startswith(sent)
    assert not sent.endswith(" ")

    await c.search("hi")
    assert calls["json"]["query"] == "hi"


async def test_brave_clips_query_and_keeps_sites(monkeypatch):
    c = BraveClient(api_key="k")
    fake, calls = _canned({"web": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search(" ".join(f"w{i}" for i in range(90)) + " site:sec.gov")
    q = calls["params"]["q"]
    assert q.endswith("site:sec.gov")
    assert len(q.split()) <= 75

    await c.search(" ".join(f"word{i:06d}" for i in range(60)) + " site:sec.gov")
    q = calls["params"]["q"]
    assert q.endswith("site:sec.gov")
    assert len(q) <= 600


async def test_ceramic_clamps_query_words_and_description_chars(monkeypatch):
    c = CeramicClient(api_key="k", description_chars=500)
    fake, calls = _canned({"result": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search(" ".join(f"w{i}" for i in range(60)))
    assert calls["json"]["query"] == " ".join(f"w{i}" for i in range(50))
    assert calls["json"]["maxDescriptionLength"] == 1000

    c = CeramicClient(api_key="k", description_chars=9000)
    fake, calls = _canned({"result": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)
    await c.search("hi")
    assert calls["json"]["maxDescriptionLength"] == 8000


async def test_ceramic_keeps_site_and_drops_dates(monkeypatch):
    c = CeramicClient(api_key="k")
    fake, calls = _canned({"result": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search("AMD 10-Q site:sec.gov after:2026-01-01 before:2026-03-31")
    assert calls["json"]["query"] == "site:sec.gov AMD 10-Q"


def test_llm_rows_match_hits_with_utm_params():
    hits = [SearchResult(url="https://a?utm_source=x"), SearchResult(url="https://b")]
    rows = llmsearch.parse_rows(
        '[{"url": "https://a?utm_source=x", "title": "A", "snippet": "sa"},'
        ' {"url": "https://b", "snippet": "sb"}]'
    )
    results = llmsearch.hits_with_rows(hits, rows, 5)
    assert [(r.url, r.snippet) for r in results] == [
        ("https://a?utm_source=x", "sa"),
        ("https://b", "sb"),
    ]


async def test_you_merges_web_and_news_and_builds_params(monkeypatch):
    payload = {
        "results": {
            "web": [
                {
                    "url": "https://a",
                    "title": "A",
                    "description": "da",
                    "snippets": ["one", "two"],
                    "page_age": "2026-07-01T00:00:00",
                },
                {"url": "https://b", "title": "", "description": "db"},
                {"title": "no url"},
            ],
            "news": [
                {"url": "https://a", "title": "dup of web"},
                {
                    "url": "https://n",
                    "title": "N",
                    "description": "dn",
                    "page_age": "2026-07-02T00:00:00",
                },
            ],
        },
        "metadata": {"search_uuid": "u", "query": "hi", "latency": 0.1},
    }
    c = YouClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b", "https://n"]
    assert results[0].snippet == "one\ntwo"
    assert results[0].published_date == "2026-07-01T00:00:00"
    assert results[1].title is None
    assert results[1].snippet == "db"
    assert results[2].snippet == "dn"
    assert calls["method"] == "POST"
    assert calls["url"] == "https://ydc-index.io/v1/search"
    assert calls["json"] == {"query": "hi", "count": 5}
    assert calls["headers"] == {"X-API-Key": "k"}


async def test_you_truncates_across_sections_and_tolerates_empty_results(monkeypatch):
    payload = {
        "results": {
            "web": [{"url": f"https://w{i}"} for i in range(3)],
            "news": [{"url": f"https://n{i}"} for i in range(3)],
        }
    }
    c = YouClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, _ = await c.search("hi", num_results=4)
    assert [r.url for r in results] == ["https://w0", "https://w1", "https://w2", "https://n0"]

    fake, calls = _canned({"results": {}, "metadata": {}})
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi", num_results=200)
    assert err is None
    assert results == []
    assert calls["json"]["count"] == 100


async def test_you_freshness_fills_open_ends(monkeypatch):
    c = YouClient(api_key="k")
    fake, calls = _canned({"results": {"web": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search("x after:2026-06-01")
    assert calls["json"]["freshness"].startswith("2026-06-01to")
    await c.search("x before:2026-06-30")
    assert calls["json"]["freshness"] == "1970-01-01to2026-06-30"
    await c.search("x")
    assert "freshness" not in calls["json"]


async def test_perplexity_maps_results_and_builds_body(monkeypatch):
    payload = {
        "results": [
            {"url": "https://a", "title": "A", "snippet": "sa", "date": "2026-07-01"},
            {"url": "https://b", "title": "B", "snippet": "sb"},
            {"title": "no url"},
        ],
        "id": "req-1",
    }
    c = PerplexityClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=25)
    assert err is None
    assert [r.url for r in results] == ["https://a", "https://b"]
    assert results[0].snippet == "sa"
    assert results[0].published_date == "2026-07-01"
    assert calls["url"] == "https://api.perplexity.ai/search"
    assert calls["json"] == {
        "query": "hi",
        "max_results": 20,
        "search_context_size": "low",
    }
    assert calls["headers"] == {"Authorization": "Bearer k"}


async def test_perplexity_fast_sets_search_type(monkeypatch):
    c = PerplexityClient(api_key="k", search_type="fast")
    fake, calls = _canned({"results": []})
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert (results, err) == ([], None)
    assert calls["json"] == {
        "query": "hi",
        "max_results": 5,
        "search_context_size": "low",
        "search_type": "fast",
    }


CLAUDE_JSON = (
    '```json\n[{"url": "https://a", "title": "A json", "snippet": "sa"},'
    ' {"url": "https://b", "snippet": "sb"},'
    ' {"url": "https://ghost", "title": "G", "snippet": "sg"}]\n```'
)


async def test_claude_search_ranks_tool_hits_with_json_snippets(monkeypatch):
    payload = {
        "content": [
            {"type": "server_tool_use", "name": "web_search", "input": {"query": "hi"}},
            {
                "type": "web_search_tool_result",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://a",
                        "title": "A",
                        "page_age": "2 d",
                    },
                    {"type": "web_search_result", "url": "https://b", "title": "B"},
                    {
                        "type": "web_search_result",
                        "url": "https://x",
                        "title": "X",
                        "page_age": "1 d",
                    },
                ],
            },
            {"type": "text", "text": CLAUDE_JSON[:40]},
            {"type": "text", "text": CLAUDE_JSON[40:]},
        ]
    }
    monkeypatch.setenv("NEEDLE_CLAUDE_SEARCH_MODEL", "claude-test")
    c = ClaudeSearchClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [(r.url, r.title, r.snippet, r.published_date) for r in results] == [
        ("https://a", "A", "sa", "2 d"),
        ("https://b", "B", "sb", None),
        ("https://x", "X", None, "1 d"),
    ]
    assert calls["url"] == "https://api.anthropic.com/v1/messages"
    assert calls["headers"] == {"x-api-key": "k", "anthropic-version": "2023-06-01"}
    body = calls["json"]
    assert body["model"] == "claude-test"
    assert body["max_tokens"] == 32000
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]


async def test_claude_search_bad_json_keeps_hits(monkeypatch):
    payload = {
        "content": [
            {
                "type": "web_search_tool_result",
                "content": [{"type": "web_search_result", "url": "https://a", "title": "A"}],
            },
            {"type": "text", "text": '[{"url": "https://a", '},
        ]
    }
    c = ClaudeSearchClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi", num_results=2)
    assert err is None
    assert [(r.url, r.title, r.snippet) for r in results] == [("https://a", "A", None)]


async def test_claude_search_tool_error_is_api_error(monkeypatch):
    payload = {
        "content": [
            {
                "type": "web_search_tool_result",
                "content": {
                    "type": "web_search_tool_result_error",
                    "error_code": "too_many_requests",
                },
            }
        ]
    }
    c = ClaudeSearchClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert results is None
    assert err == {"error_type": "api_error", "error_message": "too_many_requests"}


async def test_claude_search_ignores_tool_error_after_a_search(monkeypatch):
    payload = {
        "content": [
            {
                "type": "web_search_tool_result",
                "content": [{"type": "web_search_result", "url": "https://a", "title": "A"}],
            },
            {
                "type": "web_search_tool_result",
                "content": {
                    "type": "web_search_tool_result_error",
                    "error_code": "max_uses_exceeded",
                },
            },
            {"type": "text", "text": '[{"url": "https://a", "snippet": "sa"}]'},
        ]
    }
    c = ClaudeSearchClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, err = await c.search("hi")
    assert err is None
    assert [(r.url, r.snippet) for r in results] == [("https://a", "sa")]


async def test_claude_search_no_search_is_empty(monkeypatch):
    c = ClaudeSearchClient(api_key="k")
    fake, _ = _canned({"content": [{"type": "text", "text": "2 + 2 = 4"}]})
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.search("2+2") == ([], None)


async def test_chatgpt_search_ranks_sources_with_json_snippets(monkeypatch):
    payload = {
        "output": [
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {
                    "type": "search",
                    "sources": [
                        {"type": "url", "url": "https://a?utm_source=openai"},
                        {"type": "url", "url": "https://b"},
                        {"type": "url", "url": "https://a"},
                        {"type": "url", "url": "https://c"},
                    ],
                },
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": '[{"url": "https://a?utm_source=openai", "title": "A", "snippet": "sa"},'
                        ' {"url": "https://c", "title": "C", "snippet": "sc"},'
                        ' {"url": "https://ghost", "title": "G", "snippet": "sg"}]',
                        "annotations": [],
                    }
                ],
            },
        ]
    }
    monkeypatch.setenv("NEEDLE_CHATGPT_SEARCH_MODEL", "gpt-test")
    c = ChatGptSearchClient(api_key="k")
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    results, err = await c.search("hi", num_results=5)
    assert err is None
    assert [(r.url, r.title, r.snippet) for r in results] == [
        ("https://a", "A", "sa"),
        ("https://b", None, None),
        ("https://c", "C", "sc"),
    ]
    assert calls["url"] == "https://api.openai.com/v1/responses"
    assert calls["error_field"] == "error"
    assert calls["headers"] == {"Authorization": "Bearer k"}
    body = calls["json"]
    assert body["model"] == "gpt-test"
    assert body["max_output_tokens"] == 32000
    assert body["input"] == "hi"
    assert body["tools"] == [{"type": "web_search", "search_context_size": "low"}]
    assert body["tool_choice"] == {"type": "web_search"}
    assert body["include"] == ["web_search_call.action.sources"]


async def test_chatgpt_search_caps_results(monkeypatch):
    payload = {
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "type": "search",
                    "sources": [{"url": f"https://{i}"} for i in range(3)],
                },
            },
            {"type": "message", "content": [{"type": "output_text", "text": "[]"}]},
        ]
    }
    c = ChatGptSearchClient(api_key="k")
    fake, _ = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)
    results, _ = await c.search("hi", num_results=2)
    assert [r.url for r in results] == ["https://0", "https://1"]


def test_factory_builds_new_engines(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "gk")
    monkeypatch.setenv("SEARCHAPI_API_KEY", "sk")
    monkeypatch.setenv("BRAVE_API_KEY", "bk")
    monkeypatch.setenv("PARALLEL_API_KEY", "pk")
    monkeypatch.setenv("TAVILY_API_KEY", "tk")
    monkeypatch.setenv("LINKUP_API_KEY", "lk")
    monkeypatch.setenv("PERPLEXITY_API_KEY", "xk")
    monkeypatch.setenv("OCTEN_API_KEY", "ok")
    monkeypatch.setenv("CERAMIC_API_KEY", "ck")
    monkeypatch.setenv("YOU_API_KEY", "yk")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fk")
    monkeypatch.setenv("TINYFISH_API_KEY", "tfk")
    monkeypatch.setenv("KAGI_API_KEY", "kk")
    monkeypatch.setenv("JINA_API_KEY", "jk")
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "cdk")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dk")
    monkeypatch.setenv("SELTZ_API_KEY", "slk")
    monkeypatch.setenv("WEBIQ_API_TOKEN", "wk")
    monkeypatch.setenv("EPOCHAL_API_KEY", "epk")
    monkeypatch.setenv("YEP_API_KEY", "yek")
    monkeypatch.setenv("SOFYA_API_KEY", "sfk")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak")
    monkeypatch.setenv("OPENAI_API_KEY", "oak")
    clients = build_search_clients(
        [
            "claude-search",
            "chatgpt-search",
            "google",
            "bing",
            "brave",
            "parallel",
            "tavily",
            "linkup",
            "perplexity",
            "perplexity-fast",
            "octen",
            "octen-premier",
            "ceramic",
            "you",
            "firecrawl",
            "tinyfish",
            "kagi",
            "jina",
            "context",
            "deepseek",
            "seltz",
            "webiq",
            "epochal",
            "yep",
            "sofya",
        ]
    )
    assert isinstance(clients["google"], SerperClient)
    assert clients["google"].engine == "google"
    assert clients["google"].api_key == "gk"
    assert clients["bing"].engine == "bing"
    assert clients["bing"].api_key == "sk"
    assert isinstance(clients["brave"], BraveClient)
    assert isinstance(clients["parallel"], ParallelClient)
    assert isinstance(clients["tavily"], TavilyClient)
    assert isinstance(clients["linkup"], LinkupClient)
    assert clients["linkup"].api_key == "lk"
    assert clients["linkup"].depth == "standard"
    assert isinstance(clients["perplexity"], PerplexityClient)
    assert clients["perplexity"].api_key == "xk"
    assert clients["perplexity"].search_type is None
    assert isinstance(clients["perplexity-fast"], PerplexityClient)
    assert clients["perplexity-fast"].api_key == "xk"
    assert clients["perplexity-fast"].search_type == "fast"
    assert isinstance(clients["octen"], OctenClient)
    assert clients["octen"].api_key == "ok"
    assert isinstance(clients["octen-premier"], OctenPremierClient)
    assert clients["octen-premier"].api_key == "ok"
    assert isinstance(clients["ceramic"], CeramicClient)
    assert isinstance(clients["claude-search"], ClaudeSearchClient)
    assert clients["claude-search"].api_key == "ak"
    assert isinstance(clients["chatgpt-search"], ChatGptSearchClient)
    assert clients["chatgpt-search"].api_key == "oak"
    assert clients["ceramic"].api_key == "ck"
    assert isinstance(clients["you"], YouClient)
    assert clients["you"].api_key == "yk"
    assert isinstance(clients["firecrawl"], FirecrawlClient)
    assert clients["firecrawl"].api_key == "fk"
    assert isinstance(clients["tinyfish"], TinyFishClient)
    assert clients["tinyfish"].api_key == "tfk"
    assert isinstance(clients["kagi"], KagiClient)
    assert clients["kagi"].api_key == "kk"
    assert isinstance(clients["jina"], JinaClient)
    assert clients["jina"].api_key == "jk"
    assert clients["jina"].snippet_chars == 0
    assert isinstance(clients["context"], ContextDevClient)
    assert clients["context"].api_key == "cdk"
    assert clients["context"].engine == "context"
    assert isinstance(clients["deepseek"], DeepSeekClient)
    assert clients["deepseek"].api_key == "dk"
    assert isinstance(clients["seltz"], SeltzClient)
    assert clients["seltz"].api_key == "slk"
    assert isinstance(clients["webiq"], WebIqClient)
    assert clients["webiq"].api_key == "wk"
    assert isinstance(clients["epochal"], EpochalClient)
    assert clients["epochal"].api_key == "epk"
    assert isinstance(clients["yep"], YepClient)
    assert clients["yep"].api_key == "yek"
    assert isinstance(clients["sofya"], SofyaClient)
    assert clients["sofya"].api_key == "sfk"
    assert clients["sofya"].snippet_chars == 0


def test_factory_requires_a_key_for_keenable_lite_only(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    clients = build_search_clients(["keenable", "keenable-realtime"])
    assert clients["keenable"].api_key is None
    assert clients["keenable-realtime"].api_key is None
    with pytest.raises(ValueError, match="KEENABLE_API_KEY"):
        build_search_clients(["keenable-lite"])


def test_factory_builds_engine_variants(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "kk")
    monkeypatch.setenv("EXA_API_KEY", "ek")
    monkeypatch.setenv("PARALLEL_API_KEY", "pk")
    monkeypatch.setenv("BRAVE_API_KEY", "bk")
    monkeypatch.setenv("JINA_API_KEY", "jk")
    monkeypatch.setenv("SOFYA_API_KEY", "sfk")
    clients = build_search_clients(
        [
            "keenable",
            "keenable-realtime",
            "keenable-lite",
            "exa",
            "exa-instant",
            "exa-lite",
            "parallel",
            "parallel-turbo",
            "parallel-fast",
            "brave",
            "brave-llmcontext",
            "jina",
            "sofya",
        ],
        snippet_chars=500,
    )
    assert isinstance(clients["keenable-realtime"], KeenableClient)
    assert clients["keenable"].mode == "pro"
    assert clients["keenable"].snippet_chars == 500
    assert clients["keenable-realtime"].mode == "realtime"
    assert isinstance(clients["keenable-lite"], KeenableClient)
    assert clients["keenable-lite"].mode == "lite"
    assert clients["keenable-lite"].snippet_chars == 500
    assert isinstance(clients["exa-instant"], ExaClient)
    assert clients["exa"].search_type == "auto"
    assert clients["exa-instant"].search_type == "instant"
    assert isinstance(clients["exa-lite"], ExaClient)
    assert clients["exa-lite"].api_key == "ek"
    assert clients["exa-lite"].search_type == "lite"
    assert clients["exa-lite"].highlight_chars == 500
    assert isinstance(clients["parallel-turbo"], ParallelClient)
    assert clients["parallel"].mode == "advanced"
    assert clients["parallel-turbo"].mode == "turbo"
    assert isinstance(clients["parallel-fast"], ParallelClient)
    assert clients["parallel-fast"].mode == "fast"
    assert isinstance(clients["brave-llmcontext"], BraveLlmContextClient)
    assert clients["brave-llmcontext"].snippet_chars == 500
    assert clients["jina"].snippet_chars == 500
    assert isinstance(clients["sofya"], SofyaClient)
    assert clients["sofya"].snippet_chars == 500


def test_factory_requires_key(monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="BRAVE_API_KEY"):
        build_search_clients(["brave"])


async def test_error_passthrough(monkeypatch):
    c = ExaClient(api_key="x")

    async def fail(method, url, **kwargs):
        return None, {"error_type": "http_error", "error_message": "401"}

    monkeypatch.setattr(c, "_request_json", fail)
    results, err = await c.search("q")
    assert results is None
    assert err == {"error_type": "http_error", "error_message": "401"}


def test_rejects_zero_max_concurrency():
    with pytest.raises(ValueError):
        search_base.HttpSearchClient(max_concurrency=0)


class _CountingClient:
    def __init__(self, engine, counters):
        self.engine = engine
        self.counters = counters

    async def search(self, query, *, num_results):
        self.counters["active"] += 1
        self.counters["peak"] = max(self.counters["peak"], self.counters["active"])
        await asyncio.sleep(0)
        self.counters["active"] -= 1
        return [SearchResult(url=f"https://{self.engine}/{query}")], None


def _counting_engines():
    counters = {"active": 0, "peak": 0}
    return {name: _CountingClient(name, counters) for name in ("e1", "e2")}, counters


async def test_search_all_overlaps_and_keeps_order():
    engines, counters = _counting_engines()
    rows = await search_all(engines, ["a", "b"], num_results=5)
    assert counters["peak"] > 1
    assert len(rows) == 2 and all(len(row) == 2 for row in rows)
    assert rows[0][0].error is None and rows[0][0].results[0].url == "https://e1/a"
    assert rows[1][1].results[0].url == "https://e2/b"
    assert await search_all({}, ["a", "b"], num_results=5) == [[], []]


async def test_search_all_does_not_hold_an_engine_back_for_a_slower_one():
    fast_finished = asyncio.Event()

    class Slow:
        async def search(self, query, *, num_results):
            await fast_finished.wait()
            return [], None

    class Fast:
        seen = 0

        async def search(self, query, *, num_results):
            self.seen += 1
            if self.seen == 3:
                fast_finished.set()
            return [], None

    engines = {"slow": Slow(), "fast": Fast()}
    rows = await asyncio.wait_for(search_all(engines, ["a", "b", "c"], num_results=5), timeout=5)
    assert [len(row) for row in rows] == [2, 2, 2]


async def test_search_all_stops_the_other_searches_when_one_raises():
    stopped = asyncio.Event()

    class Blocked:
        async def search(self, query, *, num_results):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    class Broken:
        async def search(self, query, *, num_results):
            await asyncio.sleep(0)
            raise ValueError("bad payload")

    engines = {"blocked": Blocked(), "broken": Broken()}
    with pytest.raises(ExceptionGroup):
        await asyncio.wait_for(search_all(engines, ["a"], num_results=5), timeout=5)
    assert stopped.is_set()


def test_is_archive_url_needs_our_host_and_path_root():
    for url in [
        "https://huggingface.co/datasets/keenable-ai/needle-results/commit/639bb2f",
        "https://hf.co/datasets/keenable-ai/needle-results",
        "https://keenableai.github.io/needle/results/",
        "https://raw.githubusercontent.com/keenableai/needle/gh-pages/data/legal.jsonl",
        "https://www.github.com/KeenableAI/needle/blob/main/README.md",
        "github.com/keenableai/needle/blob/main/README.md",
    ]:
        assert search_base.is_archive_url(url), url
    for url in [
        "https://example.org/article?source=github.com/keenableai/needle",
        "https://github.com/keenableai/needle-tools",
        "https://huggingface.co/datasets/keenable-ai/needle-results-old",
        "https://example.org/needle-results",
        "example.org/github.com/keenableai/needle",
        "https://[broken/path",
    ]:
        assert not search_base.is_archive_url(url), url


async def test_search_all_flags_benchmark_archive_results():
    urls = [
        "https://huggingface.co/datasets/keenable-ai/needle-results/commit/639bb2f",
        "https://example.org/needle-results",
        "https://[broken/path",
    ]

    class ArchiveClient:
        engine = "e"

        async def search(self, query, *, num_results):
            return [SearchResult(url=u, title="T", snippet="the query text") for u in urls], None

    [[run]] = await search_all({"e": ArchiveClient()}, ["a"], num_results=5)
    assert [(r.url, r.snippet, r.archive) for r in run.results] == [
        (urls[0], "the query text", True),
        (urls[1], "the query text", False),
        (urls[2], "the query text", False),
    ]


def test_engines_default_to_serial_requests(monkeypatch):
    for spec in ENGINES.values():
        monkeypatch.setenv(spec.key_env, "k")
    for name, client in build_search_clients(list(ENGINES)).items():
        assert client._sem._value == 1, name


def test_build_search_clients_sets_max_concurrency(monkeypatch):
    for spec in ENGINES.values():
        monkeypatch.setenv(spec.key_env, "k")
    for name, client in build_search_clients(list(ENGINES), max_concurrency=2).items():
        assert client._sem._value == 2, name


async def test_max_concurrency_caps_in_flight(monkeypatch):
    active = 0
    peak = 0

    class FakeResp:
        status_code = 200

        def json(self):
            return {"results": []}

    class FakeHttp:
        async def request(self, method, url, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return FakeResp()

    c = search_base.HttpSearchClient(max_concurrency=2)
    monkeypatch.setattr(c, "_http", lambda: FakeHttp())
    await asyncio.gather(*[c._request_json("GET", "http://x") for _ in range(6)])
    assert peak <= 2


async def test_real_http_path_errors_as_data_and_reuse_and_close(monkeypatch):
    monkeypatch.setattr(search_base, "RETRY_BASE_S", 0.0)
    c = KeenableClient(base_url="http://127.0.0.1:1", timeout_s=2.0)
    r1, e1 = await c.search("q")
    client_after = c._client
    r2, e2 = await c.search("q")
    assert r1 is None and e1["error_type"] == "transport"
    assert r2 is None and e2["error_type"] == "transport"
    assert c._client is client_after and c._client is not None
    assert c.latencies_ms == []
    await c.aclose()
    assert c._client is None


class _SeqHttp:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = 0

    async def request(self, method, url, **kwargs):
        self.requests += 1
        return self.responses.pop(0)


class _Resp:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self.text = "boom"
        self.headers = headers or {}
        self._payload = payload

    def json(self):
        return self._payload


async def test_retries_429_then_succeeds(monkeypatch):
    monkeypatch.setattr(search_base, "RETRY_BASE_S", 0.0)
    http = _SeqHttp(
        [
            _Resp(429, headers={"retry-after": "0"}),
            _Resp(503),
            _Resp(200, {"results": [{"url": "https://a"}]}),
        ]
    )
    c = KeenableClient()
    monkeypatch.setattr(c, "_http", lambda: http)
    results, err = await c.search("q")
    assert err is None
    assert [r.url for r in results] == ["https://a"]
    assert http.requests == 3
    assert len(c.latencies_ms) == 1


@pytest.mark.parametrize(
    ("status", "attempts"), [(429, RATE_LIMIT_ATTEMPTS), (503, RETRY_ATTEMPTS)]
)
async def test_retries_exhausted_returns_last_error(monkeypatch, status, attempts):
    http = _SeqHttp([_Resp(status)] * RATE_LIMIT_ATTEMPTS)
    c = KeenableClient()
    c.retry_base_s = 0.0
    monkeypatch.setattr(c, "_http", lambda: http)
    results, err = await c.search("q")
    assert results is None
    assert err == {"error_type": "http_error", "error_message": f"{status}: boom"}
    assert http.requests == attempts
    assert c.latencies_ms == []


async def test_min_interval_spaces_requests(monkeypatch):
    sent = []

    class _TimedHttp:
        async def request(self, method, url, **kwargs):
            sent.append(asyncio.get_running_loop().time())
            return _Resp(200, {"results": []})

    c = KeenableClient()
    c.set_max_concurrency(3)
    c.min_interval_s = 0.05
    monkeypatch.setattr(c, "_http", lambda: _TimedHttp())
    await asyncio.gather(*[c.search(q) for q in "abc"])
    gaps = [b - a for a, b in zip(sent, sent[1:], strict=False)]
    assert len(sent) == 3 and min(gaps) >= 0.045


async def test_backoff_holds_the_concurrency_slot(monkeypatch):
    http = _SeqHttp([_Resp(429), _Resp(200, {"results": []}), _Resp(200, {"results": []})])
    order = []
    c = KeenableClient()
    c.retry_base_s = 0.01
    monkeypatch.setattr(c, "_http", lambda: http)

    async def run(q):
        await c.search(q)
        order.append(q)

    await asyncio.gather(run("a"), run("b"))
    assert order == ["a", "b"]
    assert http.requests == 3


def test_tinyfish_stays_under_its_rate_limit():
    assert TinyFishClient.min_interval_s >= 60 / 30


def test_octen_premier_stays_under_its_rate_limit():
    assert OctenPremierClient.min_interval_s >= 1 / 2
    assert OctenClient.min_interval_s == 0.0


async def test_non_retryable_status_fails_fast(monkeypatch):
    http = _SeqHttp([_Resp(401)])
    c = KeenableClient()
    monkeypatch.setattr(c, "_http", lambda: http)
    results, err = await c.search("q")
    assert results is None
    assert err == {"error_type": "http_error", "error_message": "401: boom"}
    assert http.requests == 1


async def test_transport_error_names_exception(monkeypatch):
    monkeypatch.setattr(search_base, "RETRY_BASE_S", 0.0)

    class FailHttp:
        async def request(self, method, url, **kwargs):
            raise httpx.ReadTimeout("")

    c = KeenableClient()
    monkeypatch.setattr(c, "_http", lambda: FailHttp())
    results, err = await c.search("q")
    assert results is None
    assert err == {"error_type": "transport", "error_message": "ReadTimeout"}


async def test_latency_recorded_only_for_ok_responses(monkeypatch):
    class OkResp:
        status_code = 200

        def json(self):
            return {"results": []}

    class BadResp:
        status_code = 404
        text = "boom"

    responses = [OkResp(), BadResp(), OkResp()]

    class FakeHttp:
        async def request(self, method, url, **kwargs):
            return responses.pop(0)

    c = KeenableClient()
    monkeypatch.setattr(c, "_http", lambda: FakeHttp())
    for _ in range(3):
        await c.search("q")
    assert len(c.latencies_ms) == 2
    assert all(v >= 0 for v in c.latencies_ms)


def test_latency_stats():
    assert latency_stats([]) is None
    assert latency_stats([100.0]) == {
        "n": 1,
        "reconnects": 0,
        "mean_ms": 100.0,
        "p50_ms": 100.0,
        "p95_ms": 100.0,
        "samples_ms": [100.0],
    }
    stats = latency_stats([float(v) for v in range(1, 101)])
    assert stats["n"] == 100
    assert stats["mean_ms"] == 50.5
    assert stats["p50_ms"] == 50.0
    assert stats["p95_ms"] == 95.0
    assert latency_stats([100.0], 3)["reconnects"] == 3


@pytest.fixture
def local_api():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["query"]
            body = json.dumps({"results": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if query == "close":
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


async def test_first_connection_is_not_timed(local_api):
    c = KeenableClient(base_url=local_api)
    for q in ("a", "b", "c"):
        _, err = await c.search(q)
        assert err is None
    await c.aclose()
    assert len(c.latencies_ms) == 2
    assert c.reconnects == 0


async def test_concurrent_first_connections_are_not_timed(local_api):
    c = KeenableClient(base_url=local_api)
    c.set_max_concurrency(2)
    await asyncio.gather(c.search("a"), c.search("b"))
    await c.search("c")
    await c.aclose()
    assert len(c.latencies_ms) == 1
    assert c.reconnects == 0


async def test_reconnect_is_timed_and_counted(local_api):
    c = KeenableClient(base_url=local_api)
    for q in ("a", "close", "b"):
        await c.search(q)
    await c.aclose()
    assert len(c.latencies_ms) == 2
    assert c.reconnects == 1


def test_parse_ops_extracts_operators():
    ops = parse_ops(OPS_QUERY)
    assert ops.text == "acme filing"
    assert ops.sites == ("sec.gov",)
    assert ops.after == date(2026, 6, 1)
    assert ops.before == date(2026, 6, 30)
    assert ops.text_with_sites() == "acme filing site:sec.gov"


def test_parse_ops_plain_query_is_identity():
    ops = parse_ops("federal reserve rate decision")
    assert ops.text == "federal reserve rate decision"
    assert ops.sites == ()
    assert ops.after is None and ops.before is None


def test_parse_ops_malformed_operators_stay_text():
    ops = parse_ops("after:yesterday site: report site:nodot before:2026-13-01")
    assert ops.text == "after:yesterday site: report site:nodot before:2026-13-01"
    assert ops.sites == ()
    assert ops.after is None and ops.before is None


def test_parse_ops_normalizes_and_dedups_hosts():
    ops = parse_ops("x site:https://SEC.gov/filings site:sec.gov")
    assert ops.sites == ("sec.gov",)


def test_parse_ops_last_date_wins():
    ops = parse_ops("x after:2026-01-01 after:2026-02-01")
    assert ops.after == date(2026, 2, 1)


async def test_brave_freshness_fills_open_ends(monkeypatch):
    c = BraveClient(api_key="k")
    fake, calls = _canned({"web": {"results": []}})
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search("x after:2026-06-01")
    assert calls["params"]["freshness"].startswith("2026-06-01to")
    await c.search("x before:2026-06-30")
    assert calls["params"]["freshness"] == "1970-01-01to2026-06-30"
    await c.search("x")
    assert "freshness" not in calls["params"]


@pytest.mark.parametrize(
    "make_client,payload,field,expected",
    [
        (
            lambda: KeenableClient(),
            {"results": []},
            "json",
            {
                "query": (
                    "acme filing site:sec.gov"
                    " published_after:2026-06-01 published_before:2026-06-30"
                )
            },
        ),
        (
            lambda: BraveClient(api_key="k"),
            {"web": {"results": []}},
            "params",
            {"q": "acme filing site:sec.gov", "freshness": "2026-06-01to2026-06-30"},
        ),
        (
            lambda: BraveLlmContextClient(api_key="k"),
            {"grounding": {"generic": []}},
            "json",
            {
                "q": "acme filing site:sec.gov",
                "freshness": "2026-06-01to2026-06-30",
            },
        ),
        (
            lambda: ExaClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": "acme filing",
                "includeDomains": ["sec.gov"],
                "startPublishedDate": "2026-06-01T00:00:00.000Z",
                "endPublishedDate": "2026-06-30T23:59:59.999Z",
            },
        ),
        (
            lambda: TavilyClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": "acme filing",
                "include_domains": ["sec.gov"],
                "start_date": "2026-06-01",
                "end_date": "2026-06-30",
            },
        ),
        (
            lambda: LinkupClient(api_key="k"),
            {"results": []},
            "json",
            {
                "q": "acme filing",
                "includeDomains": ["sec.gov"],
                "fromDate": "2026-06-01",
                "toDate": "2026-06-30",
            },
        ),
        (
            lambda: PerplexityClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": "acme filing",
                "search_domain_filter": ["sec.gov"],
                "search_after_date_filter": "06/01/2026",
                "search_before_date_filter": "06/30/2026",
            },
        ),
        (
            lambda: ParallelClient(api_key="k"),
            {"results": []},
            "json",
            {
                "search_queries": ["acme filing"],
                "advanced_settings": {
                    "max_results": 10,
                    "source_policy": {
                        "include_domains": ["sec.gov"],
                        "after_date": "2026-06-01",
                    },
                },
            },
        ),
        (
            lambda: OctenClient(api_key="k"),
            {"data": {"results": []}},
            "json",
            {
                "query": "acme filing",
                "include_domains": ["sec.gov"],
                "start_time": "2026-06-01T00:00:00Z",
                "end_time": "2026-06-30T23:59:59Z",
            },
        ),
        (
            lambda: OctenPremierClient(api_key="k"),
            {"data": {"results": []}},
            "json",
            {
                "query": "acme filing",
                "include_domains": ["sec.gov"],
                "start_time": "2026-06-01T00:00:00Z",
                "end_time": "2026-06-30T23:59:59Z",
            },
        ),
        (
            lambda: EpochalClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": "acme filing",
                "domains": ["sec.gov"],
                "published_after": "2026-06-01T00:00:00Z",
                "published_before": "2026-07-01T00:00:00Z",
            },
        ),
        (
            lambda: SofyaClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": "acme filing",
                "max_results": 10,
                "search_depth": "snippets",
                "topic": "general",
                "include_domains": ["sec.gov"],
                "freshness": "2026-06-01:2026-06-30",
            },
        ),
        (
            lambda: CeramicClient(api_key="k"),
            {"result": {"results": []}},
            "json",
            {"query": "site:sec.gov acme filing"},
        ),
        (
            lambda: DeepSeekClient(api_key="k"),
            {"results": []},
            "json",
            {
                "query": OPS_QUERY.replace(" after:", " lang:en after:"),
                "count": 10,
                "need_content": False,
            },
        ),
        (
            lambda: TinyFishClient(api_key="k"),
            {"results": []},
            "params",
            {
                "query": "acme filing",
                "include_domains": "sec.gov",
                "after_date": "2026-06-01",
                "before_date": "2026-06-30",
            },
        ),
        (
            lambda: YouClient(api_key="k"),
            {"results": {"web": []}},
            "json",
            {
                "query": "acme filing",
                "include_domains": ["sec.gov"],
                "freshness": "2026-06-01to2026-06-30",
            },
        ),
        (lambda: SerperClient(api_key="k"), {"organic": []}, "json", {"q": OPS_QUERY}),
        (lambda: JinaClient(api_key="k"), {"data": []}, "params", {"q": OPS_QUERY, "num": 10}),
        (
            lambda: ClaudeSearchClient(api_key="k", model="m"),
            {"content": []},
            "json",
            {
                "model": "m",
                "max_tokens": 32000,
                "system": llmsearch.SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": OPS_QUERY}],
                "tools": [
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 1,
                        "allowed_domains": ["sec.gov"],
                    }
                ],
            },
        ),
        (
            lambda: ChatGptSearchClient(api_key="k", model="m"),
            {"output": []},
            "json",
            {
                "model": "m",
                "reasoning": {"effort": "low"},
                "max_output_tokens": 32000,
                "instructions": llmsearch.SYSTEM_PROMPT,
                "input": OPS_QUERY,
                "tools": [
                    {
                        "type": "web_search",
                        "search_context_size": "low",
                        "filters": {"allowed_domains": ["sec.gov"]},
                    }
                ],
                "tool_choice": {"type": "web_search"},
                "include": ["web_search_call.action.sources"],
            },
        ),
    ],
)
async def test_clients_translate_operators(monkeypatch, make_client, payload, field, expected):
    c = make_client()
    fake, calls = _canned(payload)
    monkeypatch.setattr(c, "_request_json", fake)

    await c.search(OPS_QUERY)
    assert expected.items() <= calls[field].items()


class _StampResp:
    def __init__(self, status_code):
        self.status_code = status_code
        self.text = ""
        self.headers = {}

    def json(self):
        return {"results": []}


class _StampHttp:
    def __init__(self, fail_first=0, delay_s=0.0):
        self.fail_first = fail_first
        self.delay_s = delay_s
        self.stamps = []

    async def request(self, method, url, **kwargs):
        sink = search_base._REQUEST_TIMES.get()
        self.stamps.append(sink[-1] if sink else None)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        status = 429 if len(self.stamps) <= self.fail_first else 200
        return _StampResp(status)


class _StampClient(search_base.HttpSearchClient):
    def __init__(self, engine, http):
        super().__init__()
        self.engine = engine
        self.http = http

    def _http(self):
        return self.http

    async def search(self, query, *, num_results=10):
        payload, err = await self._request_json("GET", f"http://x/{query}")
        if err is not None:
            return None, err
        return [], None


def test_utc_stamp_is_iso_utc_to_the_millisecond():
    stamp = search_base.utc_stamp()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", stamp), stamp
    assert datetime.fromisoformat(stamp.replace("Z", "+00:00")).tzinfo is UTC


async def test_search_all_records_when_each_engine_was_queried():
    engines = {name: _StampClient(name, _StampHttp()) for name in ("e1", "e2")}
    before = search_base.utc_stamp()
    rows = await search_all(engines, ["a", "b"], num_results=5)
    after = search_base.utc_stamp()

    stamps = [run.queried_at for row in rows for run in row]
    assert len(stamps) == 4
    for stamp in stamps:
        assert stamp is not None and stamp.endswith("Z")
        assert before <= stamp <= after
    for qi in (0, 1):
        for ei, name in enumerate(("e1", "e2")):
            assert rows[qi][ei].queried_at == engines[name].http.stamps[qi]


async def test_queried_at_is_the_first_attempt_of_a_retried_search():
    http = _StampHttp(fail_first=1)
    client = _StampClient("e1", http)
    client.retry_base_s = 0.01
    rows = await search_all({"e1": client}, ["a"], num_results=5)
    assert len(http.stamps) == 2
    assert rows[0][0].queried_at == http.stamps[0]
    assert http.stamps[0] < http.stamps[1]


async def test_queried_at_is_isolated_across_concurrent_searches():
    engines = {
        "slow": _StampClient("slow", _StampHttp(delay_s=0.05)),
        "fast": _StampClient("fast", _StampHttp()),
    }
    rows = await search_all(engines, ["a", "b"], num_results=5)
    for qi in (0, 1):
        assert rows[qi][0].queried_at == engines["slow"].http.stamps[qi]
        assert rows[qi][1].queried_at == engines["fast"].http.stamps[qi]
    assert rows[0][0].queried_at < rows[1][0].queried_at


async def test_queried_at_is_none_when_a_client_issues_no_request():
    engines, _ = _counting_engines()
    rows = await search_all(engines, ["a"], num_results=5)
    assert [run.queried_at for run in rows[0]] == [None, None]
