import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path

from common import QUERY_FILES, REPORTS, load_history, window_rows

OUT = Path(__file__).resolve().parent / "audit" / "matcher"
PER_CELL = 10
TASKS = ("finance", "legal", "scholar")
ASK = {
    "finance": "Does any result state this answer for this company, and for this period and line item where the target names one? "
               "A figure within the stated tolerance or with a different scale word for the same amount counts.",
    "legal": "Is any result this court case (its opinion, docket or a copy of either) or the text of this CFR section?",
    "scholar": "Is any result this paper: its abstract page, full text, PDF, DOI page or a repository copy of this exact paper?",
}
SYSTEM = ("You audit the automatic answer matcher of a search benchmark. You get a target and the ranked results one search "
          "engine returned, each with title, URL and snippet. Decide only from what the results show. "
          "Reply with exactly two lines:\nverdict: yes or no\nreason: one short sentence")


def target(bench, row):
    gold = row["gold"] if isinstance(row["gold"], dict) else json.loads(row["gold"])
    origin = json.loads(row["query_origin"]) if isinstance(row["query_origin"], str) else row["query_origin"]
    return {"gold": gold, "source": origin.get("provenance", {})}


def sample(hist_path, runs_dir, seed, engines):
    w = window_rows(load_history(hist_path))
    rng = random.Random(seed)
    path = OUT / "items.json"
    old = json.load(open(path)) if path.exists() else []
    items = []
    for bench in TASKS:
        cells = {e: ([], []) for e in engines}
        for ts in sorted({r["ts"] for r in w if r["bench"] == bench}):
            d = Path(runs_dir) / "runs" / ts.replace(":", "")
            rep = json.load(open(d / REPORTS[bench]))
            gold = {}
            for line in open(d / QUERY_FILES[bench]):
                if line.strip():
                    row = json.loads(line)
                    gold[row["query_text"]] = target(bench, row)
            for e in engines:
                for i, q in enumerate(json.load(open(d / rep["engines"][e]["per_query_path"]))["per_query"]):
                    if q["search_error"] is not None:
                        continue
                    rec = {"bench": bench, "engine": e, "run": ts, "index": i, "query": q["query"], "hit": q["hit_rank"] is not None,
                           "target": gold[q["query"]],
                           "results": [{"title": x["title"], "url": x["url"], "snippet": x["snippet"]} for x in q["results"]]}
                    cells[e][0 if rec["hit"] else 1].append(rec)
        for hits, misses in cells.values():
            for pool in (hits, misses):
                items += rng.sample(pool, min(PER_CELL, len(pool)))
    for i, it in enumerate(items, len(old)):
        it["id"] = i
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(old + items, open(path, "w"), indent=1)
    print(len(items), "new items", sum(not it["results"] for it in items), "with no results")


def prompt(it):
    res = "\n\n".join(f"[{k}] {x['title']}\n{x['url']}\n{x['snippet']}" for k, x in enumerate(it["results"], 1))
    return (f"Task: {it['bench']}\nQuery: {it['query']}\nTarget: {json.dumps(it['target'], ensure_ascii=False)}\n\n"
            f"Results:\n{res}\n\nQuestion: {ASK[it['bench']]}")


def parse(text):
    m = re.search(r"verdict:\s*(yes|no)", text or "", re.IGNORECASE)
    return None if m is None else m.group(1).lower() == "yes"


async def label(slug, effort="high"):
    from dotenv import load_dotenv

    from needle.shared.llm import LLMClientError, OpenRouterClient

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    items = json.load(open(OUT / "items.json"))
    path = OUT / "labels.json"
    done = json.load(open(path)) if path.exists() else {}
    for it in items:
        if not it["results"]:
            done[str(it["id"])] = {"verdict": False, "cost": 0.0, "empty": True}
    todo = [it for it in items if done.get(str(it["id"]), {}).get("verdict") is None]
    print(slug, "items", len(items), "todo", len(todo), flush=True)
    llm = OpenRouterClient(api_key=os.environ["OPENROUTER_API_KEY"], model=slug)
    sem = asyncio.Semaphore(32)

    async def one(it):
        body = {"model": slug, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(it)}],
                "max_tokens": 32_000, "temperature": 0.0, "reasoning": {"effort": effort}, "usage": {"include": True}}
        rec = {"verdict": None, "cost": 0.0}
        try:
            async with sem:
                payload = await llm._request(body)
        except LLMClientError as exc:
            rec["error"] = str(exc)[:300]
            return str(it["id"]), rec
        text = payload["choices"][0]["message"].get("content")
        rec.update(verdict=parse(text), reason=(text or "")[:300], cost=(payload.get("usage") or {}).get("cost") or 0.0)
        return str(it["id"]), rec

    n = 0
    for coro in asyncio.as_completed([one(it) for it in todo]):
        k, rec = await coro
        done[k] = rec
        n += 1
        if n % 100 == 0:
            json.dump(done, open(path, "w"))
            print("labelled", n, "cost", round(sum(r.get("cost", 0) for r in done.values()), 2), flush=True)
    json.dump(done, open(path, "w"))
    await llm.aclose()
    print("labelled", sum(r["verdict"] is not None for r in done.values()), "of", len(items),
          "cost", round(sum(r.get("cost", 0) for r in done.values()), 2), flush=True)


def corrected_recall(items, labels, sh, engines):
    out = {e: dict(sh[e]) for e in engines}
    for b in TASKS:
        u = sh["ultimate"][b][0]
        for e in engines:
            hits = [labels[str(it["id"])]["verdict"] for it in items if it["bench"] == b and it["engine"] == e and it["hit"]]
            miss = [labels[str(it["id"])]["verdict"] for it in items if it["bench"] == b and it["engine"] == e and not it["hit"]]
            r = sh[e][b][0]
            c = r * (sum(hits) / len(hits) if hits else 1.0) + (1 - r) * (sum(miss) / len(miss) if miss else 0.0)
            out[e][b] = (c, c / u)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:])
    else:
        asyncio.run(label(sys.argv[2]))
