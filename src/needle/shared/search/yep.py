import re

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import parse_iso_date

MAX_RESULTS = 50


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


PHRASE_OR_DATE = re.compile(r'"[^"]*"|(?<!\S)(after|before):(\S+)', re.IGNORECASE)


def _query_and_filter(query: str) -> tuple[str, str]:
    dates: dict[str, str] = {}
    parts: list[str] = []
    end = 0
    for match in PHRASE_OR_DATE.finditer(query):
        key, value = match.groups()
        if value is None or (day := parse_iso_date(value)) is None:
            continue
        dates[key.lower()] = day.isoformat()
        preceding = query[end : match.start()]
        parts.append(preceding.removesuffix(" "))
        end = match.end()
        if not preceding.endswith(" ") and query.startswith(" ", end):
            end += 1
    if not dates:
        return query, ""
    parts.append(query[end:])
    clauses = [
        f'@publish_time {operator} "{dates[key]}"'
        for key, operator in (("after", ">="), ("before", "<="))
        if key in dates
    ]
    expression = " AND ".join(clauses)
    return "".join(parts), f"({expression})" if len(clauses) > 1 else expression


class YepClient(HttpSearchClient):
    engine = "yep"
    base_url = "https://platform.yep.com"

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        limit = min(num_results, MAX_RESULTS)
        text, filters = _query_and_filter(query)
        if not text.strip():
            return None, {
                "error_type": "invalid_query",
                "error_message": "Yep requires search text or a site: operator",
            }
        body: dict[str, object] = {
            "query": text,
            "lang": "en",
            "limit": limit,
            "select": ["url", "title", "description", "highlights", "publish_time"],
        }
        if filters:
            body["filter"] = filters
        payload, err = await self._request_json(
            "POST",
            f"{self.base_url}/api/v1/search",
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if err is not None:
            return None, err
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return None, {"error_type": "bad_response", "error_message": "Expected a results array"}
        results = []
        for row in rows:
            fields = row.get("fields") if isinstance(row, dict) else None
            if not isinstance(fields, dict) or (url := _text(fields.get("url"))) is None:
                continue
            highlights = fields.get("highlights")
            snippet = (
                "\n".join(s for s in highlights if isinstance(s, str) and s)
                if isinstance(highlights, list)
                else ""
            )
            results.append(
                SearchResult(
                    url=url,
                    title=_text(fields.get("title")),
                    snippet=snippet or _text(fields.get("description")),
                    published_date=_text(fields.get("publish_time")),
                )
            )
        return results[:limit], None
