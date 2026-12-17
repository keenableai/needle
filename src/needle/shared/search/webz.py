from datetime import date
from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import clipped_text, parse_ops

API_URL = "https://api.webz.io/api/news/context"
MAX_QUERY_CHARS = 750
MAX_RESULTS = 100


def _item_result(item: Any) -> SearchResult | None:
    if not isinstance(item, dict):
        return None
    article = item.get("article")
    if not isinstance(article, dict):
        return None
    url = article.get("url")
    if not url:
        return None
    chunk = item.get("chunk") if isinstance(item.get("chunk"), dict) else {}
    snippet = chunk.get("text") or article.get("summary") or None
    title = article.get("title") or None
    published = article.get("published_at") or None
    if snippet == "":
        snippet = None
    if title == "":
        title = None
    if published == "":
        published = None
    return SearchResult(
        url=str(url),
        title=str(title) if title is not None else None,
        snippet=str(snippet) if snippet is not None else None,
        published_date=str(published) if published is not None else None,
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
        body: dict[str, Any] = {
            "query": clipped_text(ops.text, MAX_QUERY_CHARS),
            "k": min(num_results, MAX_RESULTS),
        }
        if filters:
            body["filters"] = filters
        payload, err = await self._request_json(
            "POST",
            API_URL,
            json=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        if err is not None:
            return None, err
        raw = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            return None, {"error_type": "bad_json", "error_message": "results is not a list"}
        results = [r for item in raw if (r := _item_result(item)) is not None]
        return results[:num_results], None