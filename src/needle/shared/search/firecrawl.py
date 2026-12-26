import re
from datetime import date
from typing import Any

from needle.shared.metrics import normalize_url
from needle.shared.search.base import HttpSearchClient, SearchResult, clamped_chars
from needle.shared.search.queryops import (
    QueryOps,
    clipped_text,
    normalize_domain_host,
    parse_iso_date,
)

MAX_QUERY_CHARS = 500
MAX_LIMIT = 100
MIN_HIGHLIGHT_CHARS = 100
MAX_HIGHLIGHT_CHARS = 20000

_QUOTED_SPAN_RE = re.compile(r'"[^"]*"')


def _nonblank_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _parse_firecrawl_ops(query: str) -> tuple[QueryOps, bool]:
    text_parts: list[str] = []
    sites: list[str] = []
    after: date | None = None
    before: date | None = None
    invalid_site = False

    def handle_unquoted(chunk: str) -> None:
        nonlocal after, before, invalid_site
        for word in chunk.split():
            field, sep, value = word.partition(":")
            key = field.lower()
            if sep and value:
                if key == "site":
                    host = normalize_domain_host(value)
                    if not host:
                        invalid_site = True
                    elif host not in sites:
                        sites.append(host)
                    continue
                if key in ("after", "before"):
                    parsed = parse_iso_date(value)
                    if parsed is not None:
                        if key == "after":
                            after = parsed
                        else:
                            before = parsed
                        continue
            text_parts.append(word)

    pos = 0
    for match in _QUOTED_SPAN_RE.finditer(query):
        if match.start() > pos:
            handle_unquoted(query[pos : match.start()])
        text_parts.append(match.group(0))
        pos = match.end()
    if pos < len(query):
        handle_unquoted(query[pos:])

    return (
        QueryOps(text=" ".join(text_parts), sites=tuple(sites), after=after, before=before),
        invalid_site,
    )


def _bad_text_field(row: dict[str, Any], *fields: str) -> str | None:
    for field in fields:
        value = row.get(field)
        if value is not None and not isinstance(value, str):
            return field
    return None


def _validate_payload(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return "firecrawl response is not an object"
    if payload.get("success") is not True:
        return str(payload.get("error") or "firecrawl search returned success=false")
    data = payload.get("data")
    if not isinstance(data, dict):
        return "firecrawl response missing data object"
    if "web" in data:
        web = data["web"]
        if not isinstance(web, list):
            return "firecrawl response data.web is not a list"
        for row in web:
            if not isinstance(row, dict):
                return "firecrawl response data.web row is not an object"
            if bad := _bad_text_field(row, "url", "title", "description"):
                return f"firecrawl response data.web row has non-string {bad}"
    if "additionalResults" in data:
        additional = data["additionalResults"]
        if not isinstance(additional, list):
            return "firecrawl response data.additionalResults is not a list"
        for row in additional:
            if not isinstance(row, dict):
                return "firecrawl response data.additionalResults row is not an object"
            if bad := _bad_text_field(row, "role", "attachedToUrl", "url", "title", "summary"):
                return f"firecrawl response data.additionalResults row has non-string {bad}"
    return None


def _parse_additional(raw: list[Any]) -> tuple[list[SearchResult], dict[str, list[str]]]:
    results: list[SearchResult] = []
    enrichments: dict[str, list[str]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "enrichment":
            target = _nonblank_str(item.get("attachedToUrl"))
            summary = _nonblank_str(item.get("summary"))
            if target and summary:
                bucket = enrichments.setdefault(target, [])
                if summary not in bucket:
                    bucket.append(summary)
            continue
        url = _nonblank_str(item.get("url"))
        if url:
            results.append(
                SearchResult(
                    url=url,
                    title=_optional_str(item.get("title")),
                    snippet=_optional_str(item.get("summary")),
                )
            )
    return results, enrichments


def _merge_results(
    web: list[SearchResult], additional: list[SearchResult], num_results: int
) -> list[SearchResult]:
    seen_keys = {normalize_url(item.url) for item in web}
    novel_additional: list[SearchResult] = []
    for item in additional:
        key = normalize_url(item.url)
        if key not in seen_keys:
            seen_keys.add(key)
            novel_additional.append(item)

    merged: list[SearchResult] = []
    for i in range(max(len(web), len(novel_additional))):
        for batch in (web, novel_additional):
            if i >= len(batch):
                continue
            merged.append(batch[i])
            if len(merged) >= num_results:
                return merged
    return merged


class FirecrawlClient(HttpSearchClient):
    engine = "firecrawl"
    base_url = "https://api.firecrawl.dev"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        snippet_chars: int = 0,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_concurrency: int = 1,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
        )
        self.snippet_chars = snippet_chars

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        ops, invalid_site = _parse_firecrawl_ops(query)
        if invalid_site:
            return None, {
                "error_type": "invalid_query",
                "error_message": "Firecrawl needs a valid hostname after site:",
            }
        if ops.after and ops.before and ops.after > ops.before:
            return [], None
        text = ops.text or ops.text_with_sites()
        if not text:
            return None, {
                "error_type": "invalid_query",
                "error_message": "Firecrawl requires search text or a site: operator",
            }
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
            if not isinstance(r, dict):
                continue
            url = _nonblank_str(r.get("url"))
            if url is None:
                continue
            parts: list[str] = []
            if desc := _optional_str(r.get("description")):
                parts.append(desc)
            if extras := enrichments.get(url):
                parts.extend(extras)
            snippet = "\n".join(parts) if parts else None
            web.append(SearchResult(url=url, title=_optional_str(r.get("title")), snippet=snippet))
        if not additional:
            return web[:num_results], None
        return _merge_results(web, additional, num_results), None
