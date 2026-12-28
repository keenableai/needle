from datetime import date
from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import clipped_text, parse_ops

API_URL = "https://api.webz.io/api/news/context"
MAX_QUERY_CHARS = 750
MAX_QUERY_WORDS = 100
MAX_RESULTS = 100


def _query(text: str) -> str:
    return clipped_text(" ".join(text.split()[:MAX_QUERY_WORDS]), MAX_QUERY_CHARS)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _item_result(item: Any) -> SearchResult | None:
    if not isinstance(item, dict):
        return None
    article = item.get("article")
    if not isinstance(article, dict):
        return None
    url = _text(article.get("url"))
    if url is None:
        return None
    chunk = item.get("chunk")
    chunk_text = _text(chunk.get("text")) if isinstance(chunk, dict) else None
    summary = _text(article.get("summary"))
    parts = [p for p in (summary, chunk_text) if p]
    if len(parts) == 2 and (parts[1] in parts[0] or parts[0] in parts[1]):
        parts = [max(parts, key=len)]
    return SearchResult(
        url=url,
        title=_text(article.get("title")),
        snippet="\n\n".join(parts) or None,
        published_date=_text(article.get("published_at")),
    )


class WebzNewsClient(HttpSearchClient):
    engine = "webz-news"

    def __init__(self, *, api_key: str, timeout_s: float = 30.0) -> None:
        super().__init__(api_key=api_key, timeout_s=timeout_s)

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        ops = parse_ops(query)
        filters: dict[str, Any] = {}
        if ops.sites:
            filters["domain"] = list(ops.sites)
        if ops.after:
            filters["published_from"] = ops.after.isoformat()
        if ops.before and ops.before < date.max:
            filters["published_to"] = ops.before.isoformat()
        body: dict[str, Any] = {"query": _query(ops.text), "k": min(num_results, MAX_RESULTS)}
        if filters:
            body["filters"] = filters
        payload, err = await self._request_json(
            "POST",
            API_URL,
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if err is not None:
            return None, err
        raw = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            return None, {"error_type": "bad_json", "error_message": "results is not a list"}
        results = [r for item in raw if (r := _item_result(item)) is not None]
        if raw and not results:
            return None, {"error_type": "bad_json", "error_message": "no result has an article url"}
        return results[:num_results], None
