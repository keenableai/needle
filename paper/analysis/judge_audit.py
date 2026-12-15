import asyncio
import json
import os
import random
import sys
from pathlib import Path

from common import MAIN, REPORTS, ULT, load_history, window_rows

from needle.shared.judge import (
    PARSE_RETRY_SUFFIX,
    QueryProfile,
    build_judge_input,
    judge_instructions,
    parse_judgement,
)
from needle.shared.metrics import apply_redundancy_penalties, dcg_at_k, normalize_url
from needle.shared.search.base import is_archive_url
from needle.shared.search.errors import account_side

OUT = Path(__file__).resolve().parent / "audit" / "judge"
MODELS = {"gpt-6-luna": "GPT-6 Luna", "claude-opus-5.5": "Claude Opus 5.5", "gemini-4-argon": "Gemini 4 Argon"}
PER_BENCH = 50


def sample(hist_path, runs_dir):
    w = window_rows(load_history(hist_path))
    rng = random.Random(2026)
    queries, units = [], []
    for bench in ("news", "agentic_rare"):
        pool = []
        for ts in sorted({r["ts"] for r in w if r["bench"] == bench}):
            d = Path(runs_dir) / "runs" / ts.replace(":", "")
            rep = json.load(open(d / REPORTS[bench]))
            ult = json.load(open(d / rep["engines"][ULT]["per_query_path"]))["per_query"]
            pool += [(ts, i) for i, q in enumerate(ult) if q["ndcg"] is not None]
        for ts, i in sorted(rng.sample(pool, PER_BENCH)):
            d = Path(runs_dir) / "runs" / ts.replace(":", "")
            rep = json.load(open(d / REPORTS[bench]))
            pqs = {e: json.load(open(d / v["per_query_path"]))["per_query"][i] for e, v in rep["engines"].items() if e != ULT}
            first = pqs[MAIN[0]]
            qid = f"{bench}/{ts}/{i}"
            seen, engines = {}, {}
            for e, q in sorted(pqs.items()):
                status = "ok" if q["search_error"] is None else "account" if account_side(q["search_error"]) else "error"
                ids = []
                for x in q["results"] if status == "ok" else []:
                    k = (normalize_url(x["url"]), x["title"], x["snippet"])
                    if k not in seen:
                        seen[k] = len(units)
                        units.append({"id": len(units), "query_id": qid, "bench": bench, "url": x["url"], "title": x["title"],
                                      "snippet": x["snippet"], "stored": x["rating"], "archive": is_archive_url(x["url"])})
                    ids.append(seen[k])
                engines[e] = {"status": status, "units": ids}
            queries.append({"query_id": qid, "bench": bench, "run": ts, "query": first["query"], "today": first["queried_at"][:10],
                            "profile": first["query_profile"], "engines": engines})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"queries": queries, "units": units}, open(OUT / "items.json", "w"), indent=1)
    print(len(queries), "queries", len(units), "units", sum(u["archive"] for u in units), "archive")


def rater_ndcg(items, grades):
    url = {str(u["id"]): u["url"] for u in items["units"]}
    sums, ns = dict.fromkeys(MAIN, 0.0), dict.fromkeys(MAIN, 0)
    for q in items["queries"]:
        ids = {i for v in q["engines"].values() for i in v["units"]}
        if any(str(i) not in grades for i in ids):
            continue
        pool = {}
        for i in ids:
            k = normalize_url(url[str(i)])
            pool[k] = max(pool.get(k, 0), grades[str(i)])
        ideal = dcg_at_k(sorted(pool.values(), reverse=True))
        if ideal <= 0:
            continue
        for e in MAIN:
            v = q["engines"][e]
            if v["status"] == "account":
                continue
            ratings = [grades[str(i)] for i in v["units"]]
            d = dcg_at_k(apply_redundancy_penalties([url[str(i)] for i in v["units"]], ratings, query_text=q["query"])) if ratings else 0.0
            sums[e] += d / ideal
            ns[e] += 1
    return {e: sums[e] / ns[e] for e in MAIN}


async def grade(name, slug, limit=None, effort="high"):
    from dotenv import load_dotenv

    from needle.shared.llm import LLMClientError, OpenRouterClient

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    items = json.load(open(OUT / "items.json"))
    qs = {q["query_id"]: q for q in items["queries"]}
    path = OUT / f"{name}.json"
    done = json.load(open(path)) if path.exists() else {}
    for u in items["units"]:
        if u["archive"]:
            done[str(u["id"])] = {"rating": 0, "cost": 0.0, "archive": True}
    todo = [u for u in items["units"] if done.get(str(u["id"]), {}).get("rating") is None][:limit]
    print(name, slug, "units", len(items["units"]), "todo", len(todo), flush=True)
    llm = OpenRouterClient(api_key=os.environ["OPENROUTER_API_KEY"], model=slug)
    system = judge_instructions()
    sem = asyncio.Semaphore(int(os.environ.get("AUDIT_CONCURRENCY", "32")))

    async def one(u):
        q = qs[u["query_id"]]
        profile = QueryProfile(**{k: tuple(v) if isinstance(v, list) else v for k, v in q["profile"].items()}) if q["profile"] else None
        prompt = build_judge_input(q["query"], url=u["url"], title=u["title"], content=u["snippet"], today=q["today"], profile=profile)
        rec = {"rating": None, "cost": 0.0}
        for attempt in (prompt, prompt + PARSE_RETRY_SUFFIX):
            body = {"model": slug, "messages": [{"role": "system", "content": system}, {"role": "user", "content": attempt}],
                    "max_tokens": 65_536, "temperature": 0.0, "reasoning": {"effort": effort}, "usage": {"include": True}}
            try:
                async with sem:
                    payload = await llm._request(body)
            except LLMClientError as exc:
                rec["error"] = str(exc)[:300]
                break
            rec["cost"] += (payload.get("usage") or {}).get("cost") or 0.0
            j = parse_judgement(payload["choices"][0]["message"].get("content"))
            if j:
                rec["rating"] = j.rating
                break
        return str(u["id"]), rec

    n = 0
    for coro in asyncio.as_completed([one(u) for u in todo]):
        k, rec = await coro
        done[k] = rec
        n += 1
        if n % 100 == 0:
            json.dump(done, open(path, "w"))
            print(name, "graded", n, "cost", round(sum(r.get("cost", 0) for r in done.values()), 2), flush=True)
    json.dump(done, open(path, "w"))
    await llm.aclose()
    print(name, "rated", sum(r["rating"] is not None for r in done.values()), "of", len(done),
          "cost", round(sum(r.get("cost", 0) for r in done.values()), 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2], sys.argv[3])
    else:
        asyncio.run(grade(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None))
