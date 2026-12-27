from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from needle.scholar.generate import (
    ARXIV_DOMAINS,
    MAX_SUBWINDOWS,
    _subwindow_count,
    _subwindows,
    run_generate,
)
from needle.scholar.models import Paper
from needle.shared.search.base import SourceError


def test_subwindow_count_capped_by_bucket_span_days():
    assert _subwindow_count("7d", 21) == 7


def test_subwindow_count_one_window_per_candidate():
    assert _subwindow_count("1y", 21) == 21


def test_subwindow_count_capped_at_max_subwindows():
    assert _subwindow_count("1y", 40) == MAX_SUBWINDOWS


def test_subwindows_span_the_bucket_range():
    now = datetime(2026, 7, 2, tzinfo=UTC)
    wins = _subwindows("1y", now=now, count=6)
    assert len(wins) == 6
    for fr, to in wins:
        assert fr < to
    assert min(w[0] for w in wins) == (now - timedelta(days=364)).date().isoformat()
    assert max(w[1] for w in wins) == (now - timedelta(days=31)).date().isoformat()


def test_subwindows_contiguous_newest_first():
    wins = _subwindows("1y", now=datetime(2026, 7, 2, tzinfo=UTC), count=6)
    for newer, older in zip(wins, wins[1:], strict=False):
        assert newer[0] == older[1]


NOW = datetime(2026, 7, 2, 12, 0, tzinfo=UTC)
HOUR = NOW.replace(minute=0)


def _paper(n: int, domain: str, published: datetime) -> Paper:
    return Paper(
        suite="arxiv",
        title=f"Sparse Quantization Techniques for Transformer Number {n}",
        abstract="We study quantization of transformer weights for efficiency.",
        published=published,
        url=f"https://arxiv.org/abs/2607.{n:05d}",
        domain=domain,
        arxiv_id=f"2607.{n:05d}",
        doi=None,
    )


class FakeArxiv:
    def __init__(self, by_domain, bodies, fail_every=0):
        self._by_domain = by_domain
        self._bodies = bodies
        self._fail_every = fail_every
        self.body_calls = 0
        self.search_calls = 0
        self.max_results_seen = []

    async def search_domain(self, domain, *, from_date, to_date, max_results):
        self.search_calls += 1
        self.max_results_seen.append(max_results)
        if self._fail_every and self.search_calls % self._fail_every == 0:
            raise SourceError("arxiv: http_error: 503: down")
        return list(self._by_domain.get(domain, []))

    async def body(self, arxiv_id):
        self.body_calls += 1
        return self._bodies.get(arxiv_id)

    async def mdpi_path(self, doi):
        if doi.endswith("down"):
            raise SourceError("arxiv: http_error: 503: down")
        return f"1422-0067/{doi[-1]}/1/1"


class FakeEuropePmc:
    def __init__(self, fail=False):
        self._fail = fail
        self.calls = 0

    async def recent(self, *, from_date, to_date, n, seed):
        self.calls += 1
        if self._fail:
            raise SourceError("europepmc: http_error: 503: <html>\n down\n</html>")
        return []


BUCKET_MARKERS = {
    "keyword-style": "body",
    "natural-language question": "clue",
    "tip-of-the-tongue": "tot",
}


def _all_bucket_replies(papers):
    return {
        f"body {p.arxiv_id}": {
            "body": f"distinct anchor beta {p.arxiv_id}",
            "clue": f"in which trial did the compressed network reach high accuracy on held out scans {i}",
            "tot": f"wasn't there a recent paper about shrinking huge language networks so they run cheaper in area {i}",
        }
        for i, p in enumerate(papers)
    }


class FakeLLM:
    def __init__(self, reply_for):
        self._reply_for = reply_for

    async def complete(self, prompt, *, max_tokens, reasoning_effort):
        bucket = next(b for marker, b in BUCKET_MARKERS.items() if marker in prompt)
        for key, reply in self._reply_for.items():
            if key in prompt:
                if isinstance(reply, dict):
                    reply = reply[bucket]
                if isinstance(reply, Exception):
                    raise reply
                return reply, None
        return "NO_DISTINCT_QUERY", None


async def _run(
    fake_arxiv,
    llm,
    *,
    europepmc=None,
    age_buckets=("7d",),
    per_cell=2,
    seed=0,
    buckets=("title", "body"),
):
    return await run_generate(
        arxiv=fake_arxiv,
        europepmc=europepmc,
        llm=llm,
        hour_ts=HOUR,
        now=NOW,
        age_buckets=age_buckets,
        per_cell=per_cell,
        seed=seed,
        buckets=buckets,
    )


async def test_paired_rows_are_50_50():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(4)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    llm = FakeLLM({p.arxiv_id: f"distinct anchor beta {p.arxiv_id}" for p in papers})
    rows, stats = await _run(arxiv, llm, per_cell=2)
    assert stats.rows == {"title": 2, "body": 2}
    assert stats.papers == 2
    buckets = [r["query_origin"]["bucket"] for r in rows]
    assert buckets.count("title") == buckets.count("body") == 2
    keys_title = {r["gold"]["paper_key"] for r in rows if r["query_origin"]["bucket"] == "title"}
    keys_body = {r["gold"]["paper_key"] for r in rows if r["query_origin"]["bucket"] == "body"}
    assert keys_title == keys_body


async def test_all_buckets_paired_per_paper():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(4)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    llm = FakeLLM(_all_bucket_replies(papers))
    rows, stats = await _run(arxiv, llm, per_cell=2, buckets=("title", "body", "clue", "tot"))
    assert stats.rows == {"title": 2, "body": 2, "clue": 2, "tot": 2}
    assert stats.papers == 2
    keys_by_bucket = {}
    for r in rows:
        keys_by_bucket.setdefault(r["query_origin"]["bucket"], set()).add(r["gold"]["paper_key"])
    assert len(set(map(frozenset, keys_by_bucket.values()))) == 1


async def test_failed_llm_bucket_drops_the_paper():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(2)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    replies = _all_bucket_replies(papers)
    replies["body 2607.00001"]["tot"] = (
        "a paper about sparse quantization techniques for transformer models that keeps accuracy high"
    )
    llm = FakeLLM(replies)
    rows, stats = await _run(arxiv, llm, per_cell=5, buckets=("title", "body", "clue", "tot"))
    assert stats.papers == 1
    assert stats.drops == {"tot_leak": 1}
    assert stats.rows == {"title": 1, "body": 1, "clue": 1, "tot": 1}


async def test_llm_required_when_llm_buckets_requested():
    arxiv = FakeArxiv({}, {})
    with pytest.raises(ValueError, match="llm is required"):
        await _run(arxiv, None, buckets=("title", "body"))


async def test_title_only_skips_llm_and_body_fetch():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(2)]
    arxiv = FakeArxiv({"computer science": papers}, {})
    rows, stats = await _run(arxiv, None, per_cell=5, buckets=("title",))
    assert stats.rows == {"title": 2}
    assert arxiv.body_calls == 0
    assert all(r["query_origin"]["bucket"] == "title" for r in rows)


async def test_paper_dropped_when_body_fails():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(3)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers[:2]}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    llm = FakeLLM({p.arxiv_id: f"distinct anchor beta {p.arxiv_id}" for p in papers})
    rows, stats = await _run(arxiv, llm, per_cell=5)
    assert stats.papers == 2
    assert stats.drops == {"fetch": 1}
    assert stats.rows == {"title": 2, "body": 2}


async def test_leak_and_no_query_drop_the_paper():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(3)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    query_of_title_tokens_only = "sparse quantization transformer"
    llm = FakeLLM(
        {
            "body 2607.00000": "distinct anchor beta gamma",
            "body 2607.00001": query_of_title_tokens_only,
            "body 2607.00002": "NO_DISTINCT_QUERY",
        }
    )
    rows, stats = await _run(arxiv, llm, per_cell=5)
    assert stats.papers == 1
    assert stats.drops == {"body_leak": 1, "body_no_query": 1}


async def test_minus_term_drops_the_paper():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(2)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies)
    llm = FakeLLM(
        {
            "body 2607.00000": "distinct anchor beta gamma",
            "body 2607.00001": "generalized -path anchor gamma",
        }
    )
    rows, stats = await _run(arxiv, llm, per_cell=5)
    assert stats.papers == 1
    assert stats.drops == {"body_minus_term": 1}


async def test_paper_without_matchable_ids_dropped():
    good = _paper(0, "computer science", datetime(2026, 7, 1, tzinfo=UTC))
    noids = Paper(
        suite="arxiv",
        title="A Perfectly Long Enough Title Without Any Identifiers",
        abstract="abstract text",
        published=datetime(2026, 7, 1, tzinfo=UTC),
        url="https://example.org/no-ids",
        domain="computer science",
    )
    arxiv = FakeArxiv({"computer science": [good, noids]}, {good.arxiv_id: f"body {good.arxiv_id}"})
    llm = FakeLLM({f"body {good.arxiv_id}": "distinct anchor beta gamma"})
    rows, stats = await _run(arxiv, llm, per_cell=5)
    assert stats.papers == 1
    assert all(r["gold"]["ids"] for r in rows)


async def test_selected_papers_with_mdpi_dois_get_landing_ids_and_failures_count():
    published = datetime(2026, 7, 1, tzinfo=UTC)
    papers = [
        replace(_paper(0, "computer science", published), doi="10.3390/ijms25010007"),
        replace(_paper(1, "computer science", published), doi="10.3390/down"),
        replace(_paper(2, "computer science", published), doi="10.1234/other"),
    ]
    arxiv = FakeArxiv({"computer science": papers}, {})
    rows, stats = await _run(arxiv, None, per_cell=3, buckets=("title",))
    ids = {r["gold"]["paper_key"]: r["gold"]["ids"] for r in rows}
    assert ids[papers[0].arxiv_id]["mdpi"] == "1422-0067/7/1/1"
    assert "mdpi" not in ids[papers[1].arxiv_id] and "mdpi" not in ids[papers[2].arxiv_id]
    assert stats.mdpi_lookup_failed == 1


async def test_window_selection_varies_with_seed():
    papers = [_paper(i, "computer science", datetime(2026, 7, 1, tzinfo=UTC)) for i in range(40)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    llm = FakeLLM({p.arxiv_id: f"distinct anchor beta {p.arxiv_id}" for p in papers})

    async def keys(seed):
        arxiv = FakeArxiv({"computer science": papers}, bodies)
        rows, _ = await _run(arxiv, llm, per_cell=2, seed=seed)
        return {r["gold"]["paper_key"] for r in rows}

    assert await keys(1) != await keys(2)


async def test_arxiv_fetch_size_is_clamped():
    arxiv = FakeArxiv({}, {})
    llm = FakeLLM({})
    await _run(arxiv, llm, per_cell=200)
    assert arxiv.max_results_seen
    assert max(arxiv.max_results_seen) == 1000


async def test_short_cell_reported():
    papers = [_paper(0, "computer science", datetime(2026, 7, 1, tzinfo=UTC))]
    arxiv = FakeArxiv({"computer science": papers}, {"2607.00000": "body 2607.00000"})
    llm = FakeLLM({"body 2607.00000": "distinct anchor beta gamma"})
    _, stats = await _run(arxiv, llm, per_cell=5)
    assert stats.papers == 1
    assert stats.short_cells == len(ARXIV_DOMAINS)


async def test_sporadic_source_errors_are_counted_not_fatal():
    papers = [_paper(i, "computer science", NOW - timedelta(days=1)) for i in range(6)]
    bodies = {p.arxiv_id: f"body {p.arxiv_id}" for p in papers}
    arxiv = FakeArxiv({"computer science": papers}, bodies, fail_every=10)
    llm = FakeLLM({p.arxiv_id: f"distinct anchor beta {p.arxiv_id}" for p in papers})
    rows, stats = await _run(arxiv, llm, per_cell=2)
    assert rows
    assert stats.source_requests["arxiv"] == arxiv.search_calls
    assert stats.source_errors["arxiv"] == arxiv.search_calls // 10
    assert "503" in stats.source_error_samples["arxiv"]


async def test_failing_arxiv_aborts_generate():
    papers = [_paper(i, "computer science", NOW - timedelta(days=1)) for i in range(6)]
    arxiv = FakeArxiv({"computer science": papers}, {}, fail_every=2)
    with pytest.raises(SourceError, match=r"arxiv is failing \(.*503.*arxiv=5/24, europepmc=\d/6"):
        await _run(arxiv, None, europepmc=FakeEuropePmc(), buckets=("title",))
    assert arxiv.search_calls < 24


async def test_failing_europepmc_is_reported_not_fatal():
    papers = [_paper(i, "computer science", NOW - timedelta(days=1)) for i in range(6)]
    arxiv = FakeArxiv({"computer science": papers}, {})
    europepmc = FakeEuropePmc(fail=True)
    rows, stats = await _run(arxiv, None, europepmc=europepmc, buckets=("title",))
    assert rows
    assert europepmc.calls == 6
    assert stats.source_errors["europepmc"] == 6
    assert (
        stats.source_error_samples["europepmc"] == "europepmc: http_error: 503: <html> down </html>"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
