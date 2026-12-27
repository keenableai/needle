import re
from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import parse_iso_date

DATE_OPERATOR = re.compile(r'(?<!\S)(?:after|before):([^\s"]+)(?=\s|$)', re.IGNORECASE)


def _without_dates(query: str) -> str:
    spans: list[tuple[int, int]] = []
    opening: int | None = None
    escaped = False
    for i, char in enumerate(query):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            if opening is None:
                opening = i
            else:
                spans.append((opening, i + 1))
                opening = None

    parts: list[str] = []
    end = 0
    span_index = 0
    for match in DATE_OPERATOR.finditer(query):
        while span_index < len(spans) and spans[span_index][1] <= match.start():
            span_index += 1
        if span_index < len(spans) and spans[span_index][0] < match.end():
            continue
        if parse_iso_date(match.group(1)) is None:
            continue
        parts.append(query[end : match.start()])
        end = match.end()
    parts.append(query[end:])
    return "".join(parts).strip()


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _url(row: object) -> str | None:
    return _text(row.get("url")) if isinstance(row, dict) else None


def _validate(payload: Any) -> str | None:
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return "Expected a results array"
    if rows and not any(_url(row) for row in rows):
        return "Results array contains no usable URL"
    return None


class PuriliClient(HttpSearchClient):
    engine = "purili"
    base_url = "https://puri.li"

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        text = _without_dates(query)
        if not text:
            return None, {"error_type": "invalid_query", "error_message": "Expected search text"}
        payload, err = await self._request_json(
            "POST",
            f"{self.base_url}/api/search",
            json={"q": text, "page": 1, "exact": True},
            validate=_validate,
        )
        if err is not None:
            return None, err
        results = []
        for row in payload["results"]:
            if (url := _url(row)) is None:
                continue
            results.append(
                SearchResult(
                    url=url, title=_text(row.get("title")), snippet=_text(row.get("description"))
                )
            )
        return results[:num_results], None
