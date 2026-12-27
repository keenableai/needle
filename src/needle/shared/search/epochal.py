from datetime import date, timedelta
from typing import Any

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import clipped_text, parse_ops

MAX_QUERY_CHARS = 1000
MAX_RESULTS = 20


class EpochalClient(HttpSearchClient):
    engine = "epochal"
    base_url = "https://api.epochal.com"

    def __init__(self, *, api_key: str, timeout_s: float = 30.0) -> None:
        super().__init__(api_key=api_key, timeout_s=timeout_s)

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        ops = parse_ops(query)
        body: dict[str, Any] = {
            "query": clipped_text(ops.text, MAX_QUERY_CHARS),
            "num_results": min(num_results, MAX_RESULTS),
        }
        if ops.sites:
            body["domains"] = list(ops.sites)
        if ops.after:
            body["published_after"] = f"{ops.after.isoformat()}T00:00:00Z"
        if ops.before and ops.before < date.max:
            body["published_before"] = f"{(ops.before + timedelta(days=1)).isoformat()}T00:00:00Z"
        payload, err = await self._request_json(
            "POST",
            f"{self.base_url}/v1/search",
            json=body,
            headers={"x-api-key": self.api_key},
        )
        if err is not None:
            return None, err
        raw = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            return None, {"error_type": "bad_json", "error_message": "results is not a list"}
        results = [
            SearchResult(
                url=r["url"],
                title=r.get("title") or None,
                snippet=r.get("snippet") or None,
                published_date=r.get("published_at") or None,
            )
            for r in raw
            if isinstance(r, dict) and r.get("url")
        ]
        return results[:num_results], None
