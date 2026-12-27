import re
from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import parse_iso_date

PHRASE_OR_DATE = re.compile(
    r'"(?:\\.|[^"\\])*(?:"|$)|(?<!\S)(?:after|before):([^\s"]+)', re.IGNORECASE
)


def _without_dates(query: str) -> str:
    def replace(match: re.Match[str]) -> str:
        value = match.group(1)
        return "" if value is not None and parse_iso_date(value) is not None else match.group()

    return PHRASE_OR_DATE.sub(replace, query).strip()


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
