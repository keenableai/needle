# Webz self-run on NEEDLE News (2026-12-17)

Self-run only — not on the public NEEDLE leaderboard. Two engines in the pool (`webz-news`, keyless `keenable`); nDCG is normalized to that pool, not the live 28-engine 7-day mean.

| Engine | mean nDCG@5 | Queries scored | Search errors | Judge errors | p50 latency | p95 latency |
| --- | --- | --- | --- | --- | --- | --- |
| webz-news | 0.270 | 19/20 | 0 | 0 | 1463 ms | 6141 ms |
| keenable | 0.864 | 19/20 | 0 | 0 | 413 ms | 2930 ms |
| ultimate | 1.000 | 19/20 | 0 | 0 | — | — |

Command:

```bash
needle news generate --source rss --out fresh.jsonl
needle news run --queries fresh.jsonl --engines webz-news,keenable --limit 20 --num-results 5 --out ndcg.json
```