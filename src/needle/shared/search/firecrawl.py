import re
from typing import Any

import idna

from needle.shared.metrics import normalize_url
from needle.shared.search.base import HttpSearchClient, SearchResult, clamped_chars
from needle.shared.search.queryops import clipped_text, parse_ops

MAX_QUERY_CHARS = 500
MAX_LIMIT = 100
MIN_HIGHLIGHT_CHARS = 100
MAX_HIGHLIGHT_CHARS = 20000
MAX_DOMAIN_CHARS = 253

_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+$")


def _nonblank_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _normalize_domain(value: str) -> str:
    host = value.strip().lower()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    host = host.split(":", 1)[0]
    if host.startswith("*."):
        host = host[2:]
    host = host.strip(".")
    try:
        host = idna.encode(host, uts46=True).decode("ascii")
    except UnicodeError:
        return ""
    return host if len(host) <= MAX_DOMAIN_CHARS and _HOST_RE.match(host) else ""


def _has_unusable_site(text: str) -> bool:
    return any(len(word) > 5 and word[:5].lower() == "site:" for word in text.split())


def _normalize_domains(sites: tuple[str, ...]) -> list[str] | None:
    domains: list[str] = []
    seen: set[str] = set()
    for site in sites:
        host = _normalize_domain(site)
        if not host:
            return None
        if host not in seen:
            seen.add(host)
            domains.append(host)
    return domains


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
                bucket = enrichments.setdefault(normalize_url(target), [])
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
    deduped_web: list[SearchResult] = []
    web_keys: set[str] = set()
    for item in web:
        key = normalize_url(item.url)
        if key not in web_keys:
            web_keys.add(key)
            deduped_web.append(item)

    novel_additional: list[SearchResult] = []
    seen_keys = set(web_keys)
    for item in additional:
        key = normalize_url(item.url)
        if key not in seen_keys:
            seen_keys.add(key)
            novel_additional.append(item)

    merged: list[SearchResult] = []
    for i in range(max(len(deduped_web), len(novel_additional))):
        for batch in (deduped_web, novel_additional):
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
        ops = parse_ops(query)
        if _has_unusable_site(ops.text):
            return None, {
                "error_type": "invalid_query",
                "error_message": "Firecrawl needs a valid hostname after site:",
            }
        include_domains: list[str] = []
        if ops.sites:
            normalized = _normalize_domains(ops.sites)
            if normalized is None:
                return None, {
                    "error_type": "invalid_query",
                    "error_message": "Firecrawl needs a valid hostname after site:",
                }
            include_domains = normalized
        if ops.after and ops.before and ops.after > ops.before:
            return [], None
        text = ops.text or " ".join(f"site:{d}" for d in include_domains)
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
        if include_domains:
            body["includeDomains"] = include_domains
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
            if extras := enrichments.get(normalize_url(url)):
                parts.extend(extras)
            snippet = "\n".join(parts) if parts else None
            web.append(SearchResult(url=url, title=_optional_str(r.get("title")), snippet=snippet))
        if not additional:
            return web[:num_results], None
        return _merge_results(web, additional, num_results), None
