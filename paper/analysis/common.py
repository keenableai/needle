import collections
import itertools
import json
import math
import random
from datetime import datetime

DATASET = "keenable-ai/needle-results"
DATASET_REVISION = "25b9d743361ad69ea753a98bac6a584a72f207d1"
HISTORY_REVISION = "60514c682b955bbeb5ec3a4441a736041f097829"
WINDOW = ("2026-12-08T10:15Z", "2026-12-15T00:00Z")
RUN_ID_FROM, RUN_ID_TO = (t.replace(":", "") for t in WINDOW)
FIRST_WEEK = "2026-W36"
FMT = "%Y-%m-%dT%H:%MZ"
BENCHES = [("scholar", "recall"), ("news", "ndcg"), ("finance", "recall"), ("agentic_rare", "ndcg"), ("legal", "recall")]
REPORTS = {"scholar": "scholar.json", "news": "ndcg.json", "finance": "recall.json", "agentic_rare": "agentic_rare.json", "legal": "legal.json"}
QUERY_FILES = {"scholar": "scholar.jsonl", "finance": "gold.jsonl", "legal": "legal.jsonl"}
ULT = "ultimate"
VARIANTS = {"keenable": "keenable-realtime", "exa-lite": "exa", "parallel-turbo": "parallel", "parallel-fast": "parallel",
            "perplexity-fast": "perplexity", "exa-instant": "exa"}
MAIN = ("keenable-realtime exa google bing brave brave-llmcontext parallel perplexity tavily linkup tinyfish octen ceramic you "
        "firecrawl kagi jina context deepseek claude-search chatgpt-search seltz webiq epochal yep").split()
NAMES = {
    "keenable-realtime": "Keenable", "exa": "Exa", "brave-llmcontext": "Brave (LLM ctx)", "perplexity": "Perplexity",
    "parallel": "Parallel", "brave": "Brave", "you": "You.com", "linkup": "Linkup", "deepseek": "DeepSeek",
    "context": "Context", "kagi": "Kagi", "firecrawl": "Firecrawl", "chatgpt-search": "ChatGPT search",
    "google": "Google (Serper)", "octen": "Octen", "bing": "Bing (SearchAPI)", "claude-search": "Claude search",
    "jina": "Jina", "tavily": "Tavily", "tinyfish": "TinyFish", "ceramic": "Ceramic", "seltz": "Seltz",
    "webiq": "Microsoft Web IQ", "epochal": "Epochal", "yep": "Yep",
    "keenable": "Keenable Pro", "exa-lite": "Exa Lite", "parallel-turbo": "Parallel Turbo",
    "parallel-fast": "Parallel Fast", "perplexity-fast": "Perplexity Fast", "exa-instant": "Exa Instant",
}
COLORS = {
    "keenable-realtime": "#0072B2", "exa": "#009E73", "perplexity": "#D55E00", "parallel": "#E69F00",
    "google": "#56B4E9", "chatgpt-search": "#000000", "claude-search": "#CC79A7", "brave-llmcontext": "#F0E442",
    "epochal": "#7A7A00", "ultimate": "#898781",
}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RESAMPLES = 2000
SERIES = ["keenable-realtime", "exa", "perplexity", "parallel", "google", "chatgpt-search", "claude-search"]
SCHOLAR_SERIES = [*SERIES, "epochal"]


def load_history(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [r for r in rows if r["bench"] in dict(BENCHES)]


def has_row(r, metric):
    return (r.get(metric) is not None and r["num_scored"]) or r.get("account_errors")


def window_rows(rows):
    lo, hi = WINDOW
    w = [r for r in rows if lo <= r["ts"] < hi]
    full = set()
    for b, m in BENCHES:
        by_ts = collections.defaultdict(set)
        for r in w:
            if r["bench"] == b and has_row(r, m):
                by_ts[r["ts"]].add(r["engine"])
        full |= {(b, ts) for ts, es in by_ts.items() if all(e in es for e in MAIN)}
    return [r for r in w if (r["bench"], r["ts"]) in full]


def wmean(rs, metric):
    pairs = [(r[metric], r["num_scored"]) for r in rs if r.get(metric) is not None and r["num_scored"]]
    den = sum(n for _, n in pairs)
    return sum(v * n for v, n in pairs) / den if den else None


def shares(rs, engines):
    out, ult = {}, {}
    for b, m in BENCHES:
        br = [r for r in rs if r["bench"] == b]
        ult[b] = wmean([r for r in br if r["engine"] == ULT], m)
        for e in engines:
            v = wmean([r for r in br if r["engine"] == e], m)
            out.setdefault(e, {})[b] = (v, v / ult[b] if v is not None and ult[b] else None)
    return out, ult


def overall(sh, e, benches=None):
    vals = [sh[e][b][1] for b, _ in BENCHES if benches is None or b in benches]
    return sum(vals) / len(vals) if all(v is not None for v in vals) else None


def run_groups(rs, cluster="run"):
    out = {}
    for b, m in BENCHES:
        groups = collections.defaultdict(list)
        for r in rs:
            if r["bench"] == b and r.get(m) is not None and r["num_scored"]:
                groups[r["ts"][:10] if cluster == "day" else r["ts"]].append((r["engine"], r[m] * r["num_scored"], r["num_scored"]))
        out[b] = list(groups.values())
    return out


def bootstrap_overall(groups, engines, n=RESAMPLES, seed=1926):
    rnd = random.Random(seed)
    samples = collections.defaultdict(list)
    for _ in range(n):
        acc = collections.defaultdict(float)
        for _b, runs in groups.items():
            sums, wts = collections.defaultdict(float), collections.defaultdict(float)
            for _k in range(len(runs)):
                for e, s, w in runs[rnd.randrange(len(runs))]:
                    sums[e] += s
                    wts[e] += w
            u = sums[ULT] / wts[ULT]
            for e in engines:
                acc[e] += sums[e] / wts[e] / u if wts[e] else float("nan")
        for e in engines:
            samples[e].append(acc[e] / len(groups))
    return samples


def pct(xs, p):
    xs = sorted(x for x in xs if x == x)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def ci(xs):
    return pct(xs, .025), pct(xs, .975)


def sd(xs):
    xs = [x for x in xs if x == x]
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def bonferroni_z(tests, alpha=.05):
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if math.erfc(mid / math.sqrt(2)) > alpha / tests else (lo, mid)
    return (lo + hi) / 2


def ordered_pairs(base, samples, order, z):
    out = {}
    for a, b in itertools.combinations(order, 2):
        d = [x - y for x, y in zip(samples[a], samples[b], strict=True)]
        diff = base[a] - base[b]
        out[(a, b)] = abs(diff) - z * sd(d) > 0
    return out


def tau_b(x, y):
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif dx * dy > 0:
            c += 1
        else:
            d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else float("nan")


def spearman(x, y):
    def ranks(v):
        counts, start, below = collections.Counter(v), {}, 0
        for a in sorted(counts):
            start[a] = below
            below += counts[a]
        return [start[a] + (counts[a] + 1) / 2 for a in v]
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True)) / math.sqrt(sxx * syy)


def week(ts):
    return datetime.strptime(ts, FMT).strftime("%G-W%V")
