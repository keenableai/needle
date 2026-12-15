import collections
import itertools
import json
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path

from common import (
    BENCHES,
    DATASET,
    DATASET_REVISION,
    FIRST_WEEK,
    HISTORY_REVISION,
    MAIN,
    NAMES,
    REPORTS,
    RESAMPLES,
    SERIES,
    ULT,
    VARIANTS,
    WINDOW,
    bonferroni_z,
    bootstrap_overall,
    ci,
    load_history,
    ordered_pairs,
    overall,
    run_groups,
    shares,
    spearman,
    tau_b,
    week,
    window_rows,
)

from needle.shared.metrics import dcg_at_k, normalize_url
from needle.shared.search.errors import account_side, representative_error

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
AUDIT = HERE / "audit"
NDCG = ("news", "agentic_rare")
BUCKETS = ["title", "body", "clue", "tot"]
MAX_LAG_S = 300
RANK_SPAN = 5
hist_path, runs_dir = sys.argv[1], Path(sys.argv[2])
V = {}
OUT = {}


def pts(x):
    return f"{100 * x:.1f}"


def r3(x):
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "$-$.")


def r2(x):
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "$-$.")


def join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def count(n):
    return f"{n:,}"


def is_account(q):
    return q["search_error"] is not None and account_side(q["search_error"])


def sig(pairs, a, b):
    return pairs.get((a, b), pairs.get((b, a)))


def order_by(score, engines):
    return sorted(engines, key=lambda e: -score[e])


def order_tau(a, b):
    return tau_b(range(len(a)), [b.index(e) for e in a])


def judge_uncertain(q):
    return bool(q.get("judge_errors")) and q["hit_rank"] is None


def recall_ceiling(bench, entries):
    ok = [q for q in entries if q["search_error"] is None and not (bench == "finance" and judge_uncertain(q))]
    if ok:
        return float(any(q["hit_rank"] is not None for q in ok))
    if any(q["search_error"] is None for q in entries):
        return None
    return None if account_side(representative_error([q["search_error"] for q in entries])) else 0.0


def load_window_runs(w):
    runs = collections.defaultdict(list)
    keys = sorted({(r["bench"], r["ts"]) for r in w})
    for bench, ts in keys:
        d = runs_dir / "runs" / ts.replace(":", "")
        rep = json.load(open(d / REPORTS[bench]))
        pqs = {e: json.load(open(d / v["per_query_path"]))["per_query"] for e, v in rep["engines"].items() if "per_query_path" in v}
        engines = sorted(e for e in pqs if e != ULT)
        nq = len(pqs[MAIN[0]])
        assert all(len(pqs[e]) == nq and all(pqs[e][i]["query"] == pqs[MAIN[0]][i]["query"] for i in range(nq)) for e in engines)
        if bench in NDCG:
            ult = [q["ndcg"] for q in pqs[ULT]]
        else:
            ult = [recall_ceiling(bench, [pqs[e][i] for e in engines]) for i in range(nq)]
        vals = {}
        for e in engines:
            vals[e] = [None if is_account(q) or u is None or (bench == "finance" and judge_uncertain(q)) else 0.0 if q["search_error"] is not None
                       else (q["ndcg"] if bench in NDCG else float(q["hit_rank"] is not None)) for q, u in zip(pqs[e], ult, strict=True)]
        vals[ULT] = ult
        run = {"ts": ts, "vals": vals, "acct": [any(is_account(pqs[e][i]) for e in MAIN) for i in range(nq)],
               "errors": {e: (sum(q["search_error"] is not None for q in pqs[e]), nq) for e in engines}}
        if bench in NDCG:
            run["best"] = {e: [{normalize_url(x["url"]): x["rating"] for x in sorted(q.get("results") or [], key=lambda x: x["rating"] or 0)}
                               for q in pqs[e]] for e in engines}
            run["dcg"] = {e: [dcg_at_k(q["penalized_ratings"]) if q["search_error"] is None and q["penalized_ratings"] else 0.0
                              for q in pqs[e]] for e in engines}
        if bench == "news":
            run["at"] = {e: [q.get("queried_at") for q in pqs[e]] for e in MAIN}
        if bench == "scholar":
            run["bucket"] = [q["bucket"] for q in pqs[MAIN[0]]]
            run["paper"] = [q["paper_key"] for q in pqs[MAIN[0]]]
        runs[bench].append(run)
    return runs


def check_rows(runs, w):
    hist = {(r["bench"], r["ts"], r["engine"]): r for r in w}
    bad = []
    for bench, m in BENCHES:
        for run in runs[bench]:
            for e, v in run["vals"].items():
                xs = [x for x in v if x is not None]
                row = hist.get((bench, run["ts"], e))
                if row is None:
                    continue
                mean = sum(xs) / len(xs) if xs else None
                if len(xs) != row["num_scored"] or (xs and abs(mean - row[m]) > 1e-9):
                    bad.append((bench, run["ts"], e, len(xs), mean, row["num_scored"], row[m]))
    return bad


def groups_from(runs, engines, matched=False):
    out = {}
    for bench, _ in BENCHES:
        out[bench] = []
        for run in runs[bench]:
            g = []
            for e in engines + [ULT]:
                xs = [x for x, a in zip(run["vals"][e], run["acct"], strict=True) if x is not None and not (matched and a)]
                g.append((e, sum(xs), len(xs)))
            out[bench].append(g)
    return out


def shares_from(groups, engines):
    out = {}
    for bench, gs in groups.items():
        s, n = collections.defaultdict(float), collections.defaultdict(int)
        for g in gs:
            for e, x, k in g:
                s[e] += x
                n[e] += k
        u = s[ULT] / n[ULT]
        out[bench] = {e: s[e] / n[e] for e in engines + [ULT]}
        out[bench]["_u"] = u
    return {e: {b: (out[b][e], out[b][e] / out[b]["_u"]) for b in out} for e in engines + [ULT]}


def results_table(sh, order, samples, errors, latency, notes):
    best = {b: max(round(sh[e][b][0], 3) for e in order) for b, _ in BENCHES}
    lines = []
    for i, e in enumerate(order):
        lo, hi = ci(samples[e])
        cells = [rf"\textbf{{{r3(sh[e][b][0])}}}" if round(sh[e][b][0], 3) == best[b] else r3(sh[e][b][0]) for b, _ in BENCHES]
        share = pts(overall(sh, e)) if i else rf"\textbf{{{pts(overall(sh, e))}}}"
        lines.append(("\\addlinespace[3pt]\n" if i and i % 5 == 0 else "")
                     + rf"{NAMES[e]}{notes.get(e, '')} & {share} & \shareci{{{pts(lo)}}}{{{pts(hi)}}} & "
                     + " & ".join(cells) + rf" & {errors[e]:.1f} & {latency[e]} \\")
    lines.append("\\midrule\n" + r"\textit{Pooled ceiling} & \textit{100} & & " + " & ".join(rf"\textit{{{r3(sh[ULT][b][0])}}}" for b, _ in BENCHES) + r" & -- & -- \\")
    return "\n".join(lines) + "\n"


def signed(x):
    return "$0.0$" if round(100 * x, 1) == 0 else f"${100 * x:+.1f}$"


rows = load_history(hist_path)
w = window_rows(rows)
runs = load_window_runs(w)
bad = check_rows(runs, w)
print("history rows not reproduced from per-query files:", len(bad))
for b in bad[:10]:
    print("  ", b)
assert not bad

engines = sorted({r["engine"] for r in w} - {ULT})
variants = [e for e in engines if e not in MAIN]
vendors = {VARIANTS.get(e, "brave" if e == "brave-llmcontext" else e) for e in engines}
groups = groups_from(runs, engines)
sh = shares_from(groups, engines)
base = {e: overall(sh, e) for e in engines}
order = order_by(base, MAIN)
runs_n = {b: len(runs[b]) for b, _ in BENCHES}
queries_n = {b: sum(len(r["acct"]) for r in runs[b]) for b, _ in BENCHES}
days = sorted({r["ts"][:10] for b in runs for r in runs[b]})
V.update({
    "engines": len(engines), "vendors": len(vendors), "main": len(MAIN), "variants": len(variants),
    "pairs": count(len(MAIN) * (len(MAIN) - 1) // 2), "runs": count(sum(runs_n.values())),
    "query-runs": f"{sum(queries_n.values()) / 1000:.1f}k", "query-runs-exact": count(sum(queries_n.values())),
    **{f"runs-{b}": runs_n[b] for b in runs_n}, "days": len(days),
    "window-from": datetime.strptime(WINDOW[0], "%Y-%m-%dT%H:%MZ").strftime("%-d"), "window-to": datetime.strptime(days[-1], "%Y-%m-%d").strftime("%-d %B"),
})
per_run_q = {b: sorted({len(r["acct"]) for r in runs[b]}) for b, _ in BENCHES}
OUT["queries_per_run"] = per_run_q

z = bonferroni_z(len(MAIN) * (len(MAIN) - 1) // 2)
samples = bootstrap_overall(groups, engines)
day_groups = {b: [] for b, _ in BENCHES}
for b, gs in groups.items():
    by_day = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    for run, g in zip(runs[b], gs, strict=True):
        for e, x, k in g:
            by_day[run["ts"][:10]][e][0] += x
            by_day[run["ts"][:10]][e][1] += k
    day_groups[b] = [[(e, x, k) for e, (x, k) in d.items()] for d in by_day.values()]
day_samples = bootstrap_overall(day_groups, MAIN, seed=7)
m_groups = groups_from(runs, engines, matched=True)
m_sh = shares_from(m_groups, engines)
matched = {e: overall(m_sh, e) for e in MAIN}
m_samples = bootstrap_overall(m_groups, engines)
primary = ordered_pairs(base, samples, order, z)
by_day = ordered_pairs(base, day_samples, order, z)
m_order = order_by(matched, MAIN)
by_matched = ordered_pairs(matched, m_samples, m_order, z)
n_primary = sum(primary.values())
robust = sum(1 for (a, b), ok in primary.items() if ok and sig(by_day, a, b) and sig(by_matched, a, b)
             and (base[a] - base[b]) * (matched[a] - matched[b]) > 0)
unordered = [(a, b) for (a, b), ok in primary.items() if not ok]
top_group = [order[0]] + [b for a, b in unordered if a == order[0]]
assert all(not sig(primary, a, b) for a, b in itertools.combinations(top_group, 2))
V.update({"z": f"{z:.2f}", "ordered": n_primary, "unordered": len(unordered), "ordered-robust": robust,
          "ordered-day": sum(by_day.values()), "ordered-matched": sum(by_matched.values()),
          "top-group": join([NAMES[e] for e in top_group]), "top-group-n": len(top_group)})
OUT["unordered"] = [(a, b, 100 * (base[a] - base[b])) for a, b in unordered]

acct_total = collections.Counter()
acct_excl = collections.Counter()
for b, _ in BENCHES:
    for run in runs[b]:
        for e in MAIN:
            for x, u in zip(run["vals"][e], run["vals"][ULT], strict=True):
                if u is not None:
                    acct_total[e] += 1
                    acct_excl[e] += x is None
excl_share = {e: acct_excl[e] / acct_total[e] for e in MAIN}
bounds = {}


def rank(e, v):
    return 1 + sum(base[o] > v for o in MAIN if o != e)


for e in MAIN:
    lo, hi = [], []
    for b, _ in BENCHES:
        n_e = sum(1 for run in runs[b] for x, u in zip(run["vals"][e], run["vals"][ULT], strict=True) if u is not None and x is not None)
        n_all = sum(1 for run in runs[b] for u in run["vals"][ULT] if u is not None)
        f = 1 - n_e / n_all
        v, u = sh[e][b][0], sh[ULT][b][0]
        lo.append((1 - f) * v / u)
        hi.append(((1 - f) * v + f * u) / u)
    lo, hi = sum(lo) / len(lo), sum(hi) / len(hi)
    bounds[e] = (rank(e, lo), rank(e, hi))
uncertain = sorted((e for e in MAIN if bounds[e][0] - bounds[e][1] >= RANK_SPAN), key=lambda e: rank(e, base[e]))
OUT["bounds"] = {e: {"rank": rank(e, base[e]), "zero": bounds[e][0], "ceiling": bounds[e][1], "excluded": excl_share[e]} for e in MAIN}
worst_excl = max(MAIN, key=lambda e: excl_share[e])
V.update({"excl-max": f"{100 * excl_share[worst_excl]:.0f}", "excl-max-engine": NAMES[worst_excl],
          "uncertain": join([f"{NAMES[e]} {'can take ' if i == 0 else ''}any rank from {bounds[e][1]} to {bounds[e][0]}" for i, e in enumerate(uncertain)]),
          "uncertain-n": len(uncertain)})
m_queries = sum(sum(not a for a in run["acct"]) for b in runs for run in runs[b])
moved = max(MAIN, key=lambda e: abs(matched[e] - base[e]))
V.update({"matched-query-runs": count(m_queries), "matched-tau": r2(order_tau(order, m_order)),
          "matched-moved": NAMES[moved], "matched-moved-from": pts(base[moved]), "matched-moved-to": pts(matched[moved]),
          "matched-first": NAMES[m_order[0]], "matched-second": NAMES[m_order[1]]})
ci_lines = []
for e in order:
    d = [m - x for m, x in zip(m_samples[e], samples[e], strict=True)]
    lo, hi = ci(d)
    ci_lines.append(f"{NAMES[e]} & {pts(base[e])} & {pts(matched[e])} & {signed(matched[e] - base[e])} & {signed(lo)}, {signed(hi)} \\\\")
(PAPER / "table_ci.tex").write_text("\n".join(ci_lines) + "\n")

errors, latency = {}, {}
for e in MAIN:
    k = n = 0
    for b in runs:
        for run in runs[b]:
            k += run["errors"][e][0]
            n += run["errors"][e][1]
    errors[e] = 100 * k / n
    xs = [r["p50_ms"] for r in w if r["engine"] == e and r["bench"] == "news" and r.get("p50_ms")]
    latency[e] = count(round(statistics.median(xs)))
notes = {e: r"\smash{$^{\dagger" + (r"\S" if e in uncertain else "") + "}$}" for e in ("chatgpt-search", "claude-search")}
notes.update({e: r"\smash{$^\S$}" for e in uncertain if e not in notes})
(PAPER / "table_results.tex").write_text(results_table(sh, order, samples, errors, latency, notes))
lead, second = order[0], order[1]
gap = base[lead] - base[second]
contrib = {b: (sh[lead][b][1] - sh[second][b][1]) / len(BENCHES) for b, _ in BENCHES}
top_bench = max(contrib, key=contrib.get)
drop = {}
for b, _ in BENCHES:
    keep = [x for x, _ in BENCHES if x != b]
    o = {e: overall(sh, e, keep) for e in MAIN}
    oo = order_by(o, MAIN)
    drop[b] = {"leader": oo[0], "gap": o[lead] - o[second], "tau": order_tau(order, oo)}
gmin = min(drop, key=lambda b: drop[b]["gap"])
gmax = max(drop, key=lambda b: drop[b]["gap"])
TASK = {"scholar": "scholar", "news": "news", "finance": "finance", "agentic_rare": "rare", "legal": "legal"}
V.update({"lead": NAMES[lead], "second": NAMES[second], "lead-share": f"{100 * base[lead]:.0f}", "gap": pts(gap),
          "gap-top-task": TASK[top_bench], "gap-top-contrib": pts(contrib[top_bench]),
          "drop-leader-kept": "preserves" if all(d["leader"] == lead for d in drop.values()) else "does not always preserve",
          "drop-gap-min": pts(drop[gmin]["gap"]), "drop-gap-min-task": TASK[gmin],
          "drop-gap-max": pts(drop[gmax]["gap"]), "drop-gap-max-task": TASK[gmax],
          "drop-gap-top": pts(drop[top_bench]["gap"])})
OUT.update({"order": order, "base": base, "matched": matched, "drop_one": drop, "gap_by_task": contrib, "table": {
    e: {b: sh[e][b][0] for b, _ in BENCHES} for e in engines + [ULT]}, "ci": {e: ci(samples[e]) for e in engines}})

loo = {}
for b, _ in BENCHES:
    full_s, full_n, loo_s, loo_n = (collections.defaultdict(float) for _ in range(4))
    if b in NDCG:
        for run in runs[b]:
            for i, u in enumerate(run["vals"][ULT]):
                if u is None:
                    continue
                for e in MAIN:
                    if run["vals"][e][i] is None:
                        continue
                    wo = {}
                    for o in engines:
                        if o != e:
                            for url, g in run["best"][o][i].items():
                                wo[url] = max(wo.get(url, 0), g or 0)
                    ideal = dcg_at_k(sorted(wo.values(), reverse=True))
                    full_s[e] += run["vals"][e][i]
                    full_n[e] += 1
                    if ideal > 0:
                        loo_s[e] += run["dcg"][e][i] / ideal
                        loo_n[e] += 1
        loo[b] = {e: (loo_s[e] / loo_n[e]) - (full_s[e] / full_n[e]) for e in MAIN}
    else:
        for e in MAIN:
            hits = n = cw = un = 0
            for run in runs[b]:
                for i, u in enumerate(run["vals"][ULT]):
                    if u is None:
                        continue
                    un += 1
                    cw += any(run["vals"][o][i] == 1.0 for o in engines if o != e)
                    if run["vals"][e][i] is not None:
                        n += 1
                        hits += run["vals"][e][i]
            loo.setdefault(b, {})[e] = (hits / n) / (cw / un) - sh[e][b][1]
loo_overall = {e: sum(loo[b][e] for b, _ in BENCHES) / len(BENCHES) for e in MAIN}
loo_max = max(MAIN, key=lambda e: abs(loo_overall[e]))
V.update({"loo-max": pts(abs(loo_overall[loo_max])), "loo-max-engine": NAMES[loo_max],
          "loo-tau": r2(order_tau(order, order_by({e: base[e] + loo_overall[e] for e in MAIN}, MAIN)))})
OUT["loo"] = {"by_task": loo, "overall": loo_overall}

lag_full, lag_sub = collections.defaultdict(list), collections.defaultdict(list)
for run in runs["news"]:
    for i in range(len(run["acct"])):
        t = {e: datetime.strptime(run["at"][e][i], "%Y-%m-%dT%H:%M:%S.%fZ") for e in MAIN if run["at"][e][i]}
        if not t:
            continue
        t0 = min(t.values())
        for e in t:
            x = run["vals"][e][i]
            if x is None:
                continue
            lag_full[e].append(x)
            if (t[e] - t0).total_seconds() <= MAX_LAG_S:
                lag_sub[e].append(x)
mf = {e: statistics.mean(lag_full[e]) for e in MAIN}
ms = {e: statistics.mean(lag_sub[e]) for e in MAIN if lag_sub[e]}
lag_eng = [e for e in MAIN if e in ms]
lag_move = max(lag_eng, key=lambda e: abs(ms[e] - mf[e]))
V.update({"lag-kept": f"{100 * sum(map(len, lag_sub.values())) / sum(map(len, lag_full.values())):.0f}",
          "lag-tau": r2(order_tau(order_by(mf, lag_eng), order_by(ms, lag_eng))), "lag-move": r3(abs(ms[lag_move] - mf[lag_move])),
          "lag-dropped": ", ".join(NAMES[e] for e in MAIN if e not in ms) or "none"})
OUT["lag"] = {"full": mf, "subset": ms, "n_full": {e: len(lag_full[e]) for e in MAIN}, "n_subset": {e: len(lag_sub[e]) for e in MAIN}}

sch = collections.defaultdict(lambda: collections.defaultdict(list))
paper_hits = collections.defaultdict(dict)
for run in runs["scholar"]:
    for e in engines + [ULT]:
        per = collections.defaultdict(lambda: [0.0, 0])
        for i, x in enumerate(run["vals"][e]):
            if x is not None:
                per[run["bucket"][i]][0] += x
                per[run["bucket"][i]][1] += 1
                if e != ULT:
                    paper_hits[(run["ts"], run["paper"][i])][(e, run["bucket"][i])] = x
        for bk in BUCKETS:
            sch[e][bk].append(tuple(per[bk]))
rnd = random.Random(1926)
draws = [[rnd.randrange(runs_n["scholar"]) for _ in range(runs_n["scholar"])] for _ in range(RESAMPLES)]
scholar = {}
for e in engines + [ULT]:
    scholar[e] = {}
    for bk in BUCKETS:
        per = sch[e][bk]
        s, n = sum(x for x, _ in per), sum(k for _, k in per)
        boots = [sum(per[i][0] for i in d) / max(1, sum(per[i][1] for i in d)) for d in draws]
        scholar[e][bk] = {"recall": s / n, "n": n, "ci": ci(boots)}
OUT["scholar"] = scholar
sch_order = sorted(engines, key=lambda e: -scholar[e]["title"]["recall"])
best_b = {bk: max(round(scholar[e][bk]["recall"], 3) for e in engines) for bk in BUCKETS}
lines = [r"\textit{ceiling (pooled)} & " + " & ".join(rf"\textit{{{r3(scholar[ULT][bk]['recall'])}}}" for bk in BUCKETS)
         + rf" & \textit{{{sum(scholar[ULT][bk]['n'] for bk in BUCKETS):,}}} \\"]
for e in sch_order:
    cells = [rf"\textbf{{{r3(scholar[e][bk]['recall'])}}}" if round(scholar[e][bk]["recall"], 3) == best_b[bk] else r3(scholar[e][bk]["recall"]) for bk in BUCKETS]
    lines.append(" & ".join([NAMES[e], *cells, f"{sum(scholar[e][bk]['n'] for bk in BUCKETS):,}"]) + r" \\")
(PAPER / "table_buckets.tex").write_text("\n".join(lines) + "\n")


def paired(a_key, b_key, ts_runs):
    by_run = collections.defaultdict(lambda: [0.0, 0])
    for (ts, _paper), h in paper_hits.items():
        if a_key in h and b_key in h:
            by_run[ts][0] += h[a_key] - h[b_key]
            by_run[ts][1] += 1
    tot = [by_run[t] for t in ts_runs]
    mean = sum(x for x, _ in tot) / sum(k for _, k in tot)
    boots = [sum(tot[i][0] for i in d) / sum(tot[i][1] for i in d) for d in draws]
    lo, hi = ci(boots)
    return {"diff": mean, "lo": lo, "hi": hi, "n": sum(k for _, k in tot)}


ts_runs = [r["ts"] for r in runs["scholar"]]
main_body = sorted(MAIN, key=lambda e: -scholar[e]["body"]["recall"])
body_lead = main_body[0]
gaps = {e: paired((e, "title"), (e, "body"), ts_runs) for e in MAIN}
widest = max(MAIN, key=lambda e: gaps[e]["diff"])
vs = {e: paired((body_lead, "body"), (e, "body"), ts_runs) for e in main_body[1:4]}
title_r = {e: scholar[e]["title"]["recall"] for e in MAIN}
body_r = {e: scholar[e]["body"]["recall"] for e in MAIN}
high = [e for e in MAIN if title_r[e] >= .7]
OUT["scholar_paired"] = {"gaps": gaps, "lead_vs": vs}
V.update({
    "sch-runs": runs_n["scholar"], "sch-qr-min": count(min(scholar[e][bk]["n"] for e in SERIES + [ULT] for bk in BUCKETS)),
    "sch-qr-max": count(max(scholar[e][bk]["n"] for e in SERIES + [ULT] for bk in BUCKETS)),
    "sch-qr-total": count(sum(scholar[ULT][bk]["n"] for bk in BUCKETS)),
    "sch-q-min": count(min(per_run_q["scholar"])), "sch-q-max": count(max(per_run_q["scholar"])),
    "sch-high-n": len(high), "sch-low": ", ".join(NAMES[e] for e in sorted(set(MAIN) - set(high), key=lambda e: NAMES[e])),
    "sch-title-min": r2(min(title_r[e] for e in high)), "sch-title-max": r2(max(title_r[e] for e in high)),
    "sch-body-min": r2(min(body_r[e] for e in high)), "sch-body-max": r2(max(body_r[e] for e in high)),
    "sch-body-lead": NAMES[body_lead], "sch-body-lead-r": r2(body_r[body_lead]),
    "sch-body-2": NAMES[main_body[1]], "sch-body-2-r": r2(body_r[main_body[1]]),
    "sch-body-3": NAMES[main_body[2]], "sch-body-3-r": r2(body_r[main_body[2]]),
    "sch-gap-lead": r3(gaps[body_lead]["diff"]), "sch-gap-widest": r3(gaps[widest]["diff"]), "sch-gap-widest-engine": NAMES[widest],
    "sch-paired-n": count(gaps[body_lead]["n"]),
    "sch-vs": join([f"{NAMES[e]} by {r3(vs[e]['diff'])} (95\\% CI {r3(vs[e]['lo'])} to {r3(vs[e]['hi'])})" for e in vs]),
    "sch-gap-sep": "exclude" if gaps[body_lead]["lo"] > 0 and gaps[widest]["lo"] > 0 else "do not both exclude",
})

wk_rows = collections.defaultdict(list)
for r in rows:
    wk_rows[week(r["ts"])].append(r)
weeks = [k for k in sorted(wk_rows)[:-1] if k >= FIRST_WEEK]
weekly = {}
for k in weeks:
    present = sorted({r["engine"] for r in wk_rows[k]} & set(MAIN))
    wsh, _ = shares(wk_rows[k], present)
    weekly[k] = {e: overall(wsh, e) for e in present if overall(wsh, e) is not None}
panel = sorted(set.intersection(*(set(weekly[k]) for k in weeks)))
leaders = [max(weekly[k], key=weekly[k].get) for k in weeks]
taus = [tau_b([weekly[a][e] for e in panel], [weekly[b][e] for e in panel]) for a, b in itertools.pairwise(weeks)]
top = collections.Counter(leaders).most_common(1)[0]
week_ci = {}
for i, k in enumerate(weeks):
    sub = [r for r in wk_rows[k] if r["engine"] in SERIES + [ULT]]
    s = bootstrap_overall(run_groups(sub), [e for e in SERIES if e in weekly[k]], seed=100 + i)
    week_ci[k] = {e: ci(v) for e, v in s.items()}
others = [(k, leaders[i]) for i, k in enumerate(weeks) if leaders[i] != top[0]]
runner = collections.Counter(e for _, e in others).most_common(1)[0]
assert len({e for _, e in others}) == 1
V.update({"weeks": len(weeks), "weeks-led": top[1], "weeks-leader": NAMES[top[0]], "week-panel": len(panel),
          "weeks-second": NAMES[runner[0]], "weeks-second-n": runner[1], "weeks-second-last4": leaders[-4:].count(runner[0]),
          "week-tau-min": r2(min(taus)), "week-tau-max": r2(max(taus)),
          "week-first": datetime.strptime(weeks[0] + "-1", "%G-W%V-%u").strftime("%-d %B"),
          "week-last": datetime.strptime(weeks[-1] + "-7", "%G-W%V-%u").strftime("%-d %B"),
          "week-others": "; ".join(f"{NAMES[e]} leads the week of {datetime.strptime(k + '-1', '%G-W%V-%u'):%-d %B} by "
                                   f"{pts(weekly[k][e] - weekly[k][top[0]])} points" for k, e in others) or "none"})
OUT["weekly"] = {"weeks": weeks, "shares": weekly, "ci": week_ci, "leaders": leaders, "panel": panel, "taus": taus}


def qwk(xs, ys, k=5):
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(xs, ys, strict=True):
        obs[x][y] += 1
    rx = [sum(r) for r in obs]
    cy = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = sum((i - j) ** 2 * obs[i][j] for i in range(k) for j in range(k))
    den = sum((i - j) ** 2 * rx[i] * cy[j] / len(xs) for i in range(k) for j in range(k))
    return 1 - num / den


judge_dir = AUDIT / "judge"
if (judge_dir / "items.json").exists() and "--no-judge" not in sys.argv:
    from judge_audit import MODELS, PER_BENCH, rater_ndcg

    items = json.load(open(judge_dir / "items.json"))
    grades = {m: json.load(open(judge_dir / f"{m}.json")) for m in MODELS if (judge_dir / f"{m}.json").exists()}
    ids = [str(it["id"]) for it in items["units"] if all(grades[m].get(str(it["id"]), {}).get("rating") is not None for m in grades)]
    assert len(grades) == len(MODELS) and len(ids) > .99 * len(items["units"]), "judge audit incomplete"
    g = {m: {i: grades[m][i]["rating"] for i in ids} for m in grades}
    key = {str(it["id"]): it for it in items["units"]}
    rng = random.Random(42)
    rows_t = []
    judge = {}
    for m, label in MODELS.items():
        def loo_c(i, m=m):
            return sum(g[o][i] for o in g if o != m) / (len(g) - 1)
        stats = {}
        for bench in ("news", "agentic_rare", "all"):
            sel = [i for i in ids if bench in ("all", key[i]["bench"])]
            cons = [loo_c(i) for i in sel]
            stats[bench] = qwk([g[m][i] for i in sel], [round(c + 1e-9) for c in cons])
        sel = ids
        cons = [loo_c(i) for i in sel]
        clusters = collections.defaultdict(list)
        for i in sel:
            clusters[key[i]["query_id"]].append(i)
        cl = list(clusters.values())
        boots = []
        for _ in range(1000):
            s = [i for _ in cl for i in cl[rng.randrange(len(cl))]]
            boots.append(qwk([g[m][i] for i in s], [round(loo_c(i) + 1e-9) for i in s]))
        judge[m] = {"kappa": stats, "kappa_ci": ci(boots), "rho": spearman([g[m][i] for i in sel], cons),
                    "exact": sum(g[m][i] == round(c + 1e-9) for i, c in zip(sel, cons, strict=True)) / len(sel),
                    "mean": statistics.mean(g[m][i] for i in sel)}
        rows_t.append(f"{label} & {r2(stats['news'])} & {r2(stats['agentic_rare'])} & {r2(stats['all'])} & {r2(judge[m]['rho'])} & "
                      f"{100 * judge[m]['exact']:.0f} & {judge[m]['mean']:.2f} \\\\")
    (PAPER / "table_raters.tex").write_text("\n".join(rows_t) + "\n")
    pair_k = [qwk([g[a][i] for i in ids], [g[b][i] for i in ids]) for a, b in itertools.combinations(g, 2)]
    stored = [key[i]["stored"] for i in ids]
    prod = rater_ndcg(items, {str(it["id"]): it["stored"] for it in items["units"]})
    rank_rho = {m: spearman([prod[e] for e in MAIN], [rater_ndcg(items, grades_m)[e] for e in MAIN])
                for m, grades_m in ((m, {i: v["rating"] for i, v in grades[m].items() if v.get("rating") is not None}) for m in grades)}
    others_k = [judge[m]["kappa"]["all"] for m in MODELS if m != "gpt-6-luna"]
    others_mean = [judge[m]["mean"] for m in MODELS if m != "gpt-6-luna"]
    assert judge["gpt-6-luna"]["kappa"]["all"] < min(others_k) and judge["gpt-6-luna"]["mean"] < min(others_mean)
    V.update({
        "judge-queries": len({key[i]["query_id"] for i in ids}), "judge-per": PER_BENCH, "judge-units": count(len(items["units"])), "judge-scored": count(len(ids)),
        "judge-failed": "No grade failed." if len(ids) == len(items["units"]) else
        f"Grades failed for {count(len(items['units']) - len(ids))} results, so all numbers use the other {count(len(ids))}.",
        "judge-kappa": r2(judge["gpt-6-luna"]["kappa"]["all"]), "judge-kappa-lo": r2(judge["gpt-6-luna"]["kappa_ci"][0]),
        "judge-kappa-hi": r2(judge["gpt-6-luna"]["kappa_ci"][1]),
        "judge-others-min": r2(min(others_k)), "judge-others-max": r2(max(others_k)),
        "judge-mean": f"{judge['gpt-6-luna']['mean']:.2f}", "judge-mean-min": f"{min(others_mean):.2f}", "judge-mean-max": f"{max(others_mean):.2f}",
        "judge-pair-min": r2(min(pair_k)), "judge-pair-max": r2(max(pair_k)),
        "judge-rerun": r2(qwk([g["gpt-6-luna"][i] for i in ids], stored)),
        "judge-rerun-exact": f"{100 * sum(g['gpt-6-luna'][i] == s for i, s in zip(ids, stored, strict=True)) / len(ids):.0f}",
        "judge-rank-min": r2(min(rank_rho[m] for m in MODELS if m != "gpt-6-luna")),
        "judge-rank-max": r2(max(rank_rho[m] for m in MODELS if m != "gpt-6-luna")),
        "judge-rank-rerun": r2(rank_rho["gpt-6-luna"]),
        "judge-cost": f"{sum(v.get('cost', 0) for m in grades for v in grades[m].values()):.0f}",
    })
    OUT["judge"] = {"models": judge, "pairwise_kappa": pair_k, "rank_rho": rank_rho}

matcher_dir = AUDIT / "matcher"
if (matcher_dir / "labels.json").exists():
    from matcher_audit import PER_CELL, corrected_recall

    items = json.load(open(matcher_dir / "items.json"))
    labels = json.load(open(matcher_dir / "labels.json"))
    ok = [it for it in items if labels.get(str(it["id"]), {}).get("verdict") is not None]
    rate = {}
    for b in ("finance", "legal", "scholar"):
        hits = [labels[str(it["id"])]["verdict"] for it in ok if it["bench"] == b and it["hit"]]
        miss = [labels[str(it["id"])]["verdict"] for it in ok if it["bench"] == b and not it["hit"]]
        rate[b] = {"precision": sum(hits) / len(hits), "false_miss": sum(miss) / len(miss), "n_hit": len(hits), "n_miss": len(miss)}
    corr = corrected_recall(ok, labels, sh, MAIN)
    c_over = {e: overall(corr, e) for e in MAIN}
    c_order = order_by(c_over, MAIN)
    V.update({
        "matcher-items": count(len(ok)), "matcher-cell": PER_CELL,
        **{f"matcher-prec-{b}": r2(rate[b]["precision"]) for b in rate}, **{f"matcher-fm-{b}": r2(rate[b]["false_miss"]) for b in rate},
        "matcher-tau": r2(order_tau(order, c_order)),
        "matcher-top": join([NAMES[e] for e in c_order[:len(top_group)]]), "matcher-top-last": ["first", "second", "third", "fourth", "fifth"][len(top_group) - 1],
        "matcher-cost": f"{sum(v.get('cost', 0) for v in labels.values()):.0f}",
    })
    OUT["matcher"] = {"rates": rate, "corrected": c_over, "order": c_order}

sources = collections.Counter()
for run in runs["agentic_rare"]:
    for line in open(runs_dir / "runs" / run["ts"].replace(":", "") / "agentic_rare.jsonl"):
        if line.strip():
            sources[json.loads(json.loads(line)["query_origin"])["provenance"]["source"]] += 1
src_n = sum(sources.values())
V.update({"rare-drg": f"{100 * sources['deepresearchgym'] / src_n:.0f}", "rare-or": f"{100 * sources['OpenResearcher'] / src_n:.0f}",
          "rare-lrat": f"{100 * sources['LRAT-Train'] / src_n:.0f}", "rare-lrat-n": sources["LRAT-Train"], "rare-n": count(src_n),
          "sch-others": len(engines) - len(SERIES)})
assert set(sources) == {"deepresearchgym", "OpenResearcher", "LRAT-Train"}

V.update({"resamples": count(RESAMPLES), "lag-minutes": MAX_LAG_S // 60, "rank-span": RANK_SPAN})
tex = ["% Generated by analysis/numbers.py; do not edit."]
for k, v in sorted(V.items()):
    tex.append(rf"\expandafter\def\csname v@{k}\endcsname{{{v}}}")
(PAPER / "numbers.tex").write_text("\n".join(tex) + "\n")
OUT["values"] = V
OUT["snapshot"] = {"history": {"repo": "keenableai/needle", "branch": "gh-pages", "revision": HISTORY_REVISION, "path": "data/history.jsonl"},
                   "results": {"repo": DATASET, "revision": DATASET_REVISION}, "window": WINDOW, "main": MAIN, "variants": variants}
(HERE / "numbers.json").write_text(json.dumps(OUT, indent=1, default=list) + "\n")
for k, v in sorted(V.items()):
    print(f"{k:24s} {v}")
