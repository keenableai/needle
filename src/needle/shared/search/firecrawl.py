from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult, clamped_chars
from needle.shared.search.queryops import clipped_text, parse_ops

MAX_QUERY_CHARS = 500
MAX_LIMIT = 100
MIN_HIGHLIGHT_CHARS = 100
MAX_HIGHLIGHT_CHARS = 20000


def _validate_payload(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return "firecrawl response is not an object"
    if payload.get("success") is not True:
        return str(payload.get("error") or "firecrawl search returned success=false")
    data = payload.get("data")
    if not isinstance(data, dict):
        return "firecrawl response missing data object"
    web = data.get("web")
    if web is not None and not isinstance(web, list):
        return "firecrawl response data.web is not a list"
    additional = data.get("additionalResults")
    if additional is not None and not isinstance(additional, list):
        return "firecrawl response data.additionalResults is not a list"
    return None


def _parse_additional(raw: list[Any]) -> tuple[list[SearchResult], dict[str, str]]:
    results: list[SearchResult] = []
    enrichments: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "enrichment":
            target = item.get("attachedToUrl")
            summary = item.get("summary")
            if isinstance(target, str) and target and isinstance(summary, str) and summary:
                enrichments[target] = summary
            continue
        url = item.get("url")
        if isinstance(url, str) and url:
            results.append(
                SearchResult(
                    url=url,
                    title=item.get("title") or None,
                    snippet=item.get("summary") or None,
                )
            )
    return results, enrichments


def _merge_results(
    web: list[SearchResult], additional: list[SearchResult], num_results: int
) -> list[SearchResult]:
    merged: list[SearchResult] = []
    seen: set[str] = set()
    for i in range(max(len(web), len(additional))):
        for batch in (web, additional):
            if i >= len(batch):
                continue
            item = batch[i]
            if item.url in seen:
                continue
            seen.add(item.url)
            merged.append(item)
            if len(merged) >= num_results:
                return merged
    return merged


class FirecrawlClient(HttpSearchClient):
    engine = "firecrawl"
    base_url = "https://api.firecrawl.dev"

    def __init__(self, *, api_key: str, snippet_chars: int = 0, timeout_s: float = 30.0) -> None:
        super().__init__(api_key=api_key, timeout_s=timeout_s)
        self.snippet_chars = snippet_chars

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        ops = parse_ops(query)
        if ops.after and ops.before and ops.after > ops.before:
            return [], None
        text = ops.text or ops.text_with_sites()
        if not text:
            return [], None
        body: dict[str, Any] = {
            "query": clipped_text(text, MAX_QUERY_CHARS),
            "limit": min(num_results, MAX_LIMIT),
            "sources": ["web"],
        }
        if ops.sites:
            body["includeDomains"] = list(ops.sites)
        date_filter: dict[str, str] = {}
        if ops.after:
            date_filter["from"] = ops.after.isoformat()
        if ops.before:
            date_filter["to"] = ops.before.isoformat()
        if date_filter:
            body["date"] = date_filter
        if highlight_chars := clamped_chars(
            self.snippet_chars, MIN_HIGHLIGHT_CHARS, MAX_HIGHLIGHT_CHARS
        ):
            body["highlights"] = {"maxCharacters": highlight_chars}
        payload, err = await self._request_json(
            "POST",
            f"{self.base_url}/v2/search",
            error_field="error",
            validate=_validate_payload,
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if err is not None:
            return None, err
        data = payload["data"]
        additional, enrichments = _parse_additional(data.get("additionalResults") or [])
        web: list[SearchResult] = []
        for r in data.get("web") or []:
            if not isinstance(r, dict) or not r.get("url"):
                continue
            url = r["url"]
            snippet = r.get("description") or None
            if extra := enrichments.get(url):
                snippet = f"{snippet}\n{extra}" if snippet else extra
            web.append(SearchResult(url=url, title=r.get("title") or None, snippet=snippet))
        if not additional:
            return web[:num_results], None
        return _merge_results(web, additional, num_results), None
