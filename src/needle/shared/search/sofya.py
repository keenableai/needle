import re
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from typing import Any

import idna

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import QueryOps, parse_ops

BASE_URL = "https://sofya.co"
SEARCH_DEPTH = "snippets"
MAX_QUERY_CHARS = 2048
MIN_RESULTS = 1
MAX_RESULTS = 20
MAX_DOMAINS = 10
MAX_DOMAIN_CHARS = 253
MIN_DATE = date(2000, 1, 1)
RATE_LIMIT_RPS = 30

_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+$")


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def normalize_domain(value: str) -> str:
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
    if host.startswith("www."):
        host = host[4:]
    host = host.strip(".")
    try:
        host = idna.encode(host, uts46=True).decode("ascii")
    except UnicodeError:
        return ""
    return host if len(host) <= MAX_DOMAIN_CHARS and _HOST_RE.match(host) else ""


def split_negated_sites(text: str) -> tuple[str, list[str]]:
    kept: list[str] = []
    negated: list[str] = []
    for word in text.split():
        if len(word) > 6 and word[:6].lower() == "-site:":
            negated.append(word[6:])
        else:
            kept.append(word)
    return " ".join(kept), negated


def has_unusable_site(text: str, sites: Iterable[str]) -> bool:
    if any(not normalize_domain(site) for site in sites):
        return True
    return any(len(word) > 5 and word[:5].lower() == "site:" for word in text.split())


def normalize_domains(values: Iterable[str], *, max_domains: int = MAX_DOMAINS) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        host = normalize_domain(raw)
        if host and host not in seen:
            seen.add(host)
            out.append(host)
            if len(out) >= max_domains:
                break
    return out


def clip_query(text: str, max_chars: int = MAX_QUERY_CHARS) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space >= max_chars // 2:
        cut = cut[:space]
    return cut.rstrip()


def is_empty_window(ops: QueryOps, today: date) -> bool:
    if ops.after is None:
        return False
    return ops.after > today or (ops.before is not None and ops.after > ops.before)


def sofya_freshness(ops: QueryOps, today: date) -> str | None:
    if not (ops.after or ops.before):
        return None
    if ops.before is not None and ops.before < MIN_DATE:
        return None
    lo = max(ops.after, MIN_DATE) if ops.after is not None else MIN_DATE
    hi = min(ops.before, today) if ops.before is not None else today
    return f"{lo.isoformat()}:{hi.isoformat()}"


def build_sofya_search_payload(
    text: str,
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    freshness: str | None,
    num_results: int,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": clip_query(text or " ".join(f"site:{d}" for d in include), MAX_QUERY_CHARS),
        "max_results": min(max(int(num_results), MIN_RESULTS), MAX_RESULTS),
        "search_depth": SEARCH_DEPTH,
        "topic": "general",
    }
    if freshness:
        body["freshness"] = freshness
    if include:
        body["include_domains"] = list(include)
    if exclude:
        body["exclude_domains"] = list(exclude)
    return body


def _results_problem(payload: object) -> str | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return "results is not a list"
    return None


def _extract_snippet(row: dict[str, Any], snippet_chars: int) -> str | None:
    content = row.get("content")
    desc = row.get("description")
    text = ""
    if isinstance(content, str) and content.strip():
        text = content
    elif isinstance(desc, str) and desc.strip():
        text = desc
    if not text:
        return None
    if snippet_chars > 0:
        text = text[:snippet_chars]
    return text or None


class SofyaClient(HttpSearchClient):
    engine = "sofya"
    base_url = BASE_URL
    min_interval_s = 1.0 / RATE_LIMIT_RPS

    def __init__(
        self,
        *,
        api_key: str,
        snippet_chars: int = 0,
        base_url: str | None = None,
        timeout_s: float = 90.0,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout_s=timeout_s)
        self.snippet_chars = snippet_chars

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        ops = parse_ops(query)
        text, negated = split_negated_sites(ops.text)
        if has_unusable_site(text, [*ops.sites, *negated]):
            return None, {
                "error_type": "invalid_query",
                "error_message": "Sofya needs a valid hostname after site:",
            }
        include = normalize_domains(ops.sites)
        if not text and not include:
            return None, {
                "error_type": "invalid_query",
                "error_message": "Sofya requires search text or a site: operator",
            }
        today = datetime.now(UTC).date()
        if is_empty_window(ops, today):
            return [], None
        payload, err = await self._request_json(
            "POST",
            f"{self.base_url}/v1/search",
            validate=_results_problem,
            json=build_sofya_search_payload(
                text,
                include=include,
                exclude=normalize_domains(negated),
                freshness=sofya_freshness(ops, today),
                num_results=num_results,
            ),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        if err is not None:
            return None, err
        results: list[SearchResult] = []
        for r in payload["results"]:
            if not isinstance(r, dict):
                continue
            url = _text(r.get("url"))
            if url is None or not url.strip():
                continue
            results.append(
                SearchResult(
                    url=url,
                    title=_text(r.get("title")),
                    snippet=_extract_snippet(r, self.snippet_chars),
                    published_date=_text(r.get("published_date")),
                )
            )
            if len(results) >= num_results:
                break
        return results, None
