import asyncio
from dataclasses import asdict, dataclass
from typing import Any

from needle.shared.judge import (
    DEFAULT_MAX_CONTENT_CHARS,
    RATING_LABELS,
    Judgement,
    QueryProfile,
    classify_query,
    judge_one,
)
from needle.shared.llm import LLMClient
from needle.shared.metrics import (
    NDCG_K,
    apply_redundancy_penalties,
    dcg_at_k,
    normalize_url,
)
from needle.shared.recall import ULTIMATE, error_counts
from needle.shared.search import (
    SearchClient,
    SearchResult,
    SearchRun,
    latency_stats,
    search_all,
)
from needle.shared.search.errors import account_side, representative_error

ARCHIVE_JUDGEMENT = Judgement(
    rating=0,
    label=RATING_LABELS[0],
    reasoning="The result is this benchmark's own results archive.",
)


@dataclass(frozen=True)
class EvalQuery:
    text: str
    today: str


@dataclass(frozen=True)
class QueryRun:
    searches: list[SearchRun]
    judgements: list[list[Judgement | None]]
    n_judged: int
    profile: dict[str, Any] | None


def _score_query(
    query: EvalQuery,
    results: list[SearchResult] | None,
    search_error: dict[str, str] | None,
    judgements: list[Judgement | None],
    *,
    k: int,
    profile: dict[str, Any] | None,
    idcg: float | None = None,
    queried_at: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "query": query.text,
        "today": query.today,
        "query_profile": profile,
        "queried_at": queried_at,
        "ndcg": None,
        "dcg": None,
        "ratings": [],
        "penalized_ratings": [],
        "results": [],
        "n_results": 0,
        "judge_errors": 0,
        "search_error": search_error,
    }
    if search_error is not None:
        if idcg and not account_side(search_error):
            out["dcg"] = out["ndcg"] = 0.0
        return out
    results = results or []
    out["n_results"] = len(results)
    ratings = [j.rating if j is not None else None for j in judgements]
    rated = [r for r in ratings if r is not None]
    out["ratings"] = ratings
    out["judge_errors"] = len(ratings) - len(rated)
    if len(rated) == len(ratings):
        penalized = apply_redundancy_penalties(
            [r.url for r in results], rated, query_text=query.text
        )
        out["penalized_ratings"] = penalized
        out["dcg"] = dcg_at_k(penalized, k=k)
        if idcg:
            out["ndcg"] = out["dcg"] / idcg
    out["results"] = [
        {
            "url": r.url,
            "title": r.title,
            "snippet": r.snippet,
            "published_date": r.published_date,
            "rating": j.rating if j is not None else None,
            "label": j.label if j is not None else None,
            "reasoning": j.reasoning if j is not None else None,
            "gates": (j.gates or None) if j is not None else None,
            "penalized": out["penalized_ratings"][i] if out["penalized_ratings"] else None,
        }
        for i, (r, j) in enumerate(zip(results, judgements, strict=True))
    ]
    return out


def _ultimate_query(query: EvalQuery, run: QueryRun, *, num_results: int, k: int) -> dict[str, Any]:
    if run.searches and all(s.error is not None for s in run.searches):
        error = representative_error([s.error for s in run.searches if s.error is not None])
        return _score_query(query, None, error, [], k=k, profile=run.profile)
    best: dict[str, tuple[SearchResult, Judgement | None]] = {}
    for search, judgements in zip(run.searches, run.judgements, strict=True):
        results, err = search.results, search.error
        if err is not None:
            continue
        for r, j in zip(results or [], judgements, strict=True):
            norm = normalize_url(r.url)
            cur = best.get(norm)
            if cur is None:
                best[norm] = (r, j)
            elif j is not None and (cur[1] is None or j.rating > cur[1].rating):
                best[norm] = (r, j)
    judged = [(r, j) for r, j in best.values() if j is not None]
    if not judged:
        pooled = [r for r, _ in best.values()]
        return _score_query(query, pooled, None, [None] * len(pooled), k=k, profile=run.profile)
    ordered = sorted(judged, key=lambda rj: -rj[1].rating)[:num_results]
    return _score_query(
        query,
        [r for r, _ in ordered],
        None,
        [j for _, j in ordered],
        k=k,
        profile=run.profile,
    )


def _fully_judged(run: QueryRun) -> bool:
    return all(j is not None for judgements in run.judgements for j in judgements)


def _summarize(
    per_query: list[dict[str, Any]], *, latencies_ms: list[float], reconnects: int = 0
) -> dict[str, Any]:
    for pq in per_query:
        pq["score"] = pq["ndcg"]
    scored = [pq["ndcg"] for pq in per_query if pq["ndcg"] is not None]
    return {
        "mean_ndcg": sum(scored) / len(scored) if scored else 0.0,
        "num_scored": len(scored),
        **error_counts(per_query),
        "judge_errors": sum(pq["judge_errors"] for pq in per_query),
        "latency": latency_stats(latencies_ms, reconnects),
        "per_query": per_query,
    }


async def run_ndcg(
    queries: list[EvalQuery],
    engines: dict[str, SearchClient],
    judge: LLMClient,
    *,
    num_results: int = 5,
    k: int = NDCG_K,
    judge_concurrency: int = 8,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    concurrent_search: bool = False,
) -> dict[str, Any]:
    names = list(engines)
    judge_sem = asyncio.Semaphore(judge_concurrency)

    async def judge_pair(
        query: EvalQuery, doc: SearchResult, profile: QueryProfile | None
    ) -> Judgement | None:
        if doc.archive:
            return ARCHIVE_JUDGEMENT
        async with judge_sem:
            judgement, _err = await judge_one(
                judge,
                query.text,
                url=doc.url,
                title=doc.title,
                published=doc.published_date,
                content=doc.snippet,
                today=query.today,
                max_content_chars=max_content_chars,
                profile=profile,
            )
        return judgement

    async def classify(query: EvalQuery) -> QueryProfile | None:
        async with judge_sem:
            profile, _err = await classify_query(judge, query.text, today=query.today)
        return profile

    async def judge_query(
        query: EvalQuery, searches: list[SearchRun], profile: QueryProfile | None
    ) -> QueryRun:
        keyed: list[list[tuple]] = []
        unique: dict[tuple, SearchResult] = {}
        for search in searches:
            keys = []
            if search.error is None:
                for r in search.results or []:
                    key = (normalize_url(r.url), r.title, r.snippet, r.published_date)
                    keys.append(key)
                    unique.setdefault(key, r)
            keyed.append(keys)
        judged = await asyncio.gather(*[judge_pair(query, doc, profile) for doc in unique.values()])
        by_key = dict(zip(unique.keys(), judged, strict=True))
        return QueryRun(
            searches=searches,
            judgements=[[by_key[key] for key in keys] for keys in keyed],
            n_judged=len(unique),
            profile=asdict(profile) if profile is not None else None,
        )

    searches_by_query, profiles = await asyncio.gather(
        search_all(
            engines,
            [q.text for q in queries],
            num_results=num_results,
            concurrent_search=concurrent_search,
        ),
        asyncio.gather(*[classify(q) for q in queries]),
    )
    query_outs = await asyncio.gather(
        *[
            judge_query(query, searches, profile)
            for query, searches, profile in zip(queries, searches_by_query, profiles, strict=True)
        ]
    )

    ultimate_pqs = [
        _ultimate_query(query, run, num_results=num_results, k=k)
        for query, run in zip(queries, query_outs, strict=True)
    ]
    idcgs = [
        (pq["dcg"] or None) if _fully_judged(run) else None
        for pq, run in zip(ultimate_pqs, query_outs, strict=True)
    ]
    for pq, idcg in zip(ultimate_pqs, idcgs, strict=True):
        if idcg:
            pq["ndcg"] = 1.0

    engines_out: dict[str, dict[str, Any]] = {}
    for ni, name in enumerate(names):
        per_query = []
        for query, run, idcg in zip(queries, query_outs, idcgs, strict=True):
            search = run.searches[ni]
            per_query.append(
                _score_query(
                    query,
                    search.results,
                    search.error,
                    run.judgements[ni],
                    k=k,
                    profile=run.profile,
                    idcg=idcg,
                    queried_at=search.queried_at,
                )
            )
        engines_out[name] = _summarize(
            per_query,
            latencies_ms=engines[name].latencies_ms,
            reconnects=engines[name].reconnects,
        )
    if names:
        engines_out[ULTIMATE] = _summarize(ultimate_pqs, latencies_ms=[])

    return {
        "num_queries": len(queries),
        "num_results": num_results,
        "k": k,
        "max_content_chars": max_content_chars,
        "judged_pairs": sum(run.n_judged for run in query_outs),
        "engines": engines_out,
    }
