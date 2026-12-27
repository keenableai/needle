from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import parse_ops


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


class PuriliClient(HttpSearchClient):
    engine = "purili"
    base_url = "https://puri.li"

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        text = parse_ops(query).text_with_sites()
        if not text:
            return None, {"error_type": "invalid_query", "error_message": "Expected search text"}
        payload, err = await self._request_json(
            "GET",
            f"{self.base_url}/api/search",
            params={"q": text, "page": 1, "exact": 1},
        )
        if err is not None:
            return None, err
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return None, {"error_type": "bad_response", "error_message": "Expected a results array"}
        results = []
        for row in rows:
            if not isinstance(row, dict) or (url := _text(row.get("url"))) is None:
                continue
            results.append(
                SearchResult(
                    url=url, title=_text(row.get("title")), snippet=_text(row.get("description"))
                )
            )
        return results[:num_results], None
