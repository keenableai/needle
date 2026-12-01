import json

import tldextract

from needle.shared.search.base import HttpSearchClient, SearchResult
from needle.shared.search.queryops import QueryOps, clipped_text, parse_ops

MAX_QUERY_CHARS = 512
MAX_RESULTS = 50
TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def _filter(ops: QueryOps) -> str:
    clauses = []
    if ops.sites:
        roots = [TLD_EXTRACT(site).top_domain_under_public_suffix or site for site in ops.sites]
        domains = list(dict.fromkeys(roots))
        clauses.append(f"@domain IN {json.dumps(domains)}")
    if ops.after:
        clauses.append(f'@publish_time >= "{ops.after.isoformat()}"')
    if ops.before:
        clauses.append(f'@publish_time <= "{ops.before.isoformat()}"')
    expression = " AND ".join(clauses)
    return f"({expression})" if len(clauses) > 1 else expression


class YepClient(HttpSearchClient):
    engine = "yep"
    base_url = "https://platform.yep.com"

    async def search(
        self, query: str, *, num_results: int = 10
    ) -> tuple[list[SearchResult] | None, dict[str, str] | None]:
        if num_results <= 0:
            return [], None
        ops = parse_ops(query)
        limit = min(num_results, MAX_RESULTS)
        body = {
            "query": clipped_text(ops.text, MAX_QUERY_CHARS),
            "lang": "en",
            "limit": limit,
            "select": ["url", "title", "description", "highlights", "publish_time"],
        }
        if filters := _filter(ops):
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
            if not isinstance(fields, dict) or not fields.get("url"):
                continue
            highlights = fields.get("highlights")
            snippet = (
                "\n".join(s for s in highlights if isinstance(s, str) and s)
                if isinstance(highlights, list)
                else ""
            )
            results.append(
                SearchResult(
                    url=fields["url"],
                    title=fields.get("title"),
                    snippet=snippet or fields.get("description"),
                    published_date=fields.get("publish_time"),
                )
            )
        return results[:limit], None
