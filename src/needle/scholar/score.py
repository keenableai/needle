from dataclasses import dataclass
from typing import Any

from needle.scholar.idconv import IdConverter
from needle.scholar.ids import MATCH_FIELDS, PaperIds, extract_ids
from needle.shared.recall import (
    build_match_rows,
    first_rank,
    group_recall,
    recall_summary,
    run_known_item_eval,
    scored_queries,
)
from needle.shared.search import DEFAULT_SNIPPET_CHARS, SearchClient, SearchResult


@dataclass(frozen=True)
class GoldPaper:
    text: str
    paper_key: str
    ids: dict[str, str]
    bucket: str


def ids_match(gold: dict[str, str], found: PaperIds) -> bool:
    return any(k in MATCH_FIELDS and v in getattr(found, k) for k, v in gold.items())


def _summary(per_query: list[dict], latency: dict | None) -> dict[str, Any]:
    return {
        **recall_summary(per_query, latency),
        "by_bucket": group_recall(scored_queries(per_query), lambda pq: pq["bucket"]),
    }


async def run_papers(
    queries: list[GoldPaper],
    engines: dict[str, SearchClient],
    *,
    num_results: int = 5,
    snippet_chars: int = DEFAULT_SNIPPET_CHARS,
    idconv: IdConverter | None = None,
    concurrent_search: bool = False,
) -> dict[str, Any]:
    async def eval_engine(query: GoldPaper, results: list[SearchResult] | None, err: Any) -> dict:
        pq: dict[str, Any] = {
            "query": query.text,
            "paper_key": query.paper_key,
            "bucket": query.bucket,
            "hit_rank": None,
            "n_results": 0,
            "results": [],
            "search_error": err,
        }
        if err is not None:
            return pq
        results = results or []
        pq["n_results"] = len(results)
        gold_title = query.ids.get("title", "")
        found = [
            extract_ids(r, snippet_chars=snippet_chars, gold_title=gold_title) for r in results
        ]
        if idconv is not None and "pmid" in query.ids:
            pending = [f for f in found if f.pmcid and not f.pmid]
            if pending:
                mapping = await idconv.pmc_to_pmid(sorted({p for f in pending for p in f.pmcid}))
                for f in pending:
                    f.pmid = {v for p in f.pmcid if (v := mapping.get(p))}
        matches = [
            not r.archive and ids_match(query.ids, f) for r, f in zip(results, found, strict=True)
        ]
        pq["results"] = build_match_rows(results, found, matches, snippet_chars=snippet_chars)
        pq["hit_rank"] = first_rank(matches)
        return pq

    return await run_known_item_eval(
        queries,
        engines,
        eval_engine,
        _summary,
        num_results=num_results,
        snippet_chars=snippet_chars,
        concurrent_search=concurrent_search,
    )
