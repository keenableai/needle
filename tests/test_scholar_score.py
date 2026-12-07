import pytest

from needle.scholar.ids import PaperIds
from needle.scholar.score import GoldPaper, ids_match, run_papers
from needle.shared.search import SearchResult


def _r(url, title="", snippet=""):
    return SearchResult(url=url, title=title, snippet=snippet)


class FakeEngine:
    def __init__(self, engine, table):
        self.engine = engine
        self.latencies_ms = []
        self.reconnects = 0
        self._table = table

    async def search(self, query, *, num_results=10):
        entry = self._table.get(query)
        if isinstance(entry, dict) and (err := entry.get("error")):
            boom = {"error_type": "http_error", "error_message": "boom"}
            return None, err if isinstance(err, dict) else boom
        return (entry or [])[:num_results], None

    async def aclose(self):
        pass


def test_ids_match():
    assert ids_match({"arxiv": "2506.12345"}, PaperIds(arxiv={"2506.12345"}))
    assert ids_match({"doi": "10.1/x", "pmid": "9"}, PaperIds(pmid={"9"}))
    assert ids_match({"doi": "10.1/x"}, PaperIds(doi={"10.1/other", "10.1/x"}))
    assert not ids_match({"arxiv": "2506.12345"}, PaperIds(arxiv={"2506.99999"}))
    assert not ids_match({"doi": "10.1/x"}, PaperIds())


def test_ids_match_mdpi_landing_path_needs_the_same_journal():
    gold = {"doi": "10.3390/ijms25010001", "mdpi": "1422-0067/25/1/1"}
    assert ids_match(gold, PaperIds(mdpi={"1422-0067/25/1/1"}))
    assert not ids_match(gold, PaperIds(mdpi={"1424-8220/25/1/1"}))
    assert not ids_match({"doi": "10.3390/ijms25010001"}, PaperIds(mdpi={"1422-0067/25/1/1"}))


async def test_archive_result_never_matches_even_with_the_gold_id_in_its_url():
    gold = _gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001")
    archive = _r("https://github.com/keenableai/needle/issues?q=arxiv.org/abs/2506.00001")
    report = await run_papers([gold], {"e": FakeEngine("e", {"q1": [archive]})})
    pq = report["engines"]["e"]["per_query"][0]
    assert pq["results"][0]["ids"] == {"arxiv": ["2506.00001"]}
    assert pq["hit_rank"] is None


async def test_title_match_scores_a_page_with_no_inline_identifier():
    title = "kelp mediated parasite removal by forage fish"
    gold = _gold("q1", "body", {"doi": "10.1002/ece3.74809", "title": title}, "10.1002/ece3.74809")
    table = {
        "q1": [
            _r("https://example.org/a", "Parasite removal in kelp forests"),
            _r("https://example.org/b", "Kelp-Mediated Parasite Removal by Forage Fish | Ecology"),
        ]
    }
    report = await run_papers([gold], {"e": FakeEngine("e", table)})
    pq = report["engines"]["e"]["per_query"][0]
    assert pq["hit_rank"] == 2
    assert [r["matched"] for r in pq["results"]] == [False, True]
    assert pq["results"][1]["ids"] == {"title": [title]}


async def test_a_correction_naming_the_paper_is_not_the_paper():
    title = "kelp mediated parasite removal by forage fish"
    gold = _gold("q1", "title", {"doi": "10.1002/ece3.74809", "title": title}, "10.1002/ece3.74809")
    table = {
        "q1": [
            _r(
                "https://example.org/c",
                "Correction to: Kelp-Mediated Parasite Removal by Forage Fish",
            ),
            _r("https://example.org/b", "Kelp-Mediated Parasite Removal by Forage Fish | Ecology"),
        ]
    }
    report = await run_papers([gold], {"e": FakeEngine("e", table)})
    pq = report["engines"]["e"]["per_query"][0]
    assert pq["hit_rank"] == 2
    assert [r["matched"] for r in pq["results"]] == [False, True]


async def test_title_in_the_snippet_alone_is_not_a_match():
    title = "kelp mediated parasite removal by forage fish"
    gold = _gold("q1", "body", {"doi": "10.1002/ece3.74809", "title": title}, "10.1002/ece3.74809")
    citing = _r(
        "https://example.org/c",
        "A review of cleaning symbioses",
        "As shown in Kelp-Mediated Parasite Removal by Forage Fish, cleaning is common.",
    )
    report = await run_papers([gold], {"e": FakeEngine("e", {"q1": [citing]})})
    assert report["engines"]["e"]["per_query"][0]["hit_rank"] is None


async def test_archive_result_never_matches_by_title():
    title = "kelp mediated parasite removal by forage fish"
    gold = _gold("q1", "title", {"arxiv": "2506.00001", "title": title}, "2506.00001")
    archive = _r(
        "https://github.com/keenableai/needle/issues/1",
        "Kelp-Mediated Parasite Removal by Forage Fish",
    )
    report = await run_papers([gold], {"e": FakeEngine("e", {"q1": [archive]})})
    assert report["engines"]["e"]["per_query"][0]["hit_rank"] is None


def _gold(text, bucket, ids, paper_key):
    return GoldPaper(text=text, paper_key=paper_key, ids=ids, bucket=bucket)


async def test_recall_mrr_and_rank():
    queries = [
        _gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001"),
        _gold("q2", "title", {"arxiv": "2506.00002"}, "2506.00002"),
    ]
    engine = FakeEngine(
        "keenable",
        {
            "q1": [
                _r("https://other.com"),
                _r("https://arxiv.org/abs/2506.00001", snippet="a preprint"),
            ],
            "q2": [_r("https://nope.com")],
        },
    )
    engine.latencies_ms = [50.0]
    report = await run_papers(queries, {"keenable": engine}, num_results=5)
    e = report["engines"]["keenable"]
    first, second = e["per_query"][0]["results"]
    assert first["matched"] is False
    assert second["matched"] is True
    assert second["snippet"] == "a preprint"
    assert e["num_scored"] == 2
    assert e["recall_at_k"] == 0.5
    assert e["mrr_at_k"] == pytest.approx(0.25)
    assert e["by_bucket"]["title"]["recall_at_k"] == 0.5
    assert e["latency"] == {
        "n": 1,
        "reconnects": 0,
        "mean_ms": 50.0,
        "p50_ms": 50.0,
        "p95_ms": 50.0,
        "samples_ms": [50.0],
    }


@pytest.mark.parametrize(
    ("message", "account", "score", "by_bucket"),
    [
        ("503: overloaded", 0, 0.0, {"title": {"n": 1, "recall_at_k": 0.0}}),
        ("401: Unauthorized", 1, None, {}),
    ],
)
async def test_search_error_scoring(message, account, score, by_bucket):
    queries = [_gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001")]
    error = {"error_type": "http_error", "error_message": message}
    engine = FakeEngine("exa", {"q1": {"error": error}})
    report = await run_papers(queries, {"exa": engine}, num_results=5)
    e = report["engines"]["exa"]
    assert (e["search_errors"], e["account_errors"], e["service_errors"]) == (
        1,
        account,
        1 - account,
    )
    assert e["num_scored"] == 1 - account
    assert (e["recall_at_k"], e["mrr_at_k"]) == (0.0, 0.0)
    assert e["per_query"][0]["score"] == score
    assert e["by_bucket"] == by_bucket


async def test_hit_on_second_id_in_snippet():
    queries = [_gold("q1", "body", {"doi": "10.5678/gold"}, "gold")]
    engine = FakeEngine(
        "keenable",
        {"q1": [_r("https://agg.example/list", snippet="cites 10.1234/other and 10.5678/gold")]},
    )
    report = await run_papers(queries, {"keenable": engine}, num_results=5)
    assert report["engines"]["keenable"]["recall_at_k"] == 1.0


async def test_title_and_body_reported_separately():
    queries = [
        _gold("t1", "title", {"arxiv": "2506.00001"}, "2506.00001"),
        _gold("b1", "body", {"arxiv": "2506.00001"}, "2506.00001"),
        _gold("t2", "title", {"arxiv": "2506.00002"}, "2506.00002"),
        _gold("b2", "body", {"arxiv": "2506.00002"}, "2506.00002"),
    ]
    engine = FakeEngine(
        "keenable",
        {
            "t1": [_r("https://arxiv.org/abs/2506.00001")],
            "b1": [_r("https://nope.com")],
            "t2": [_r("https://arxiv.org/abs/2506.00002")],
            "b2": [_r("https://arxiv.org/abs/2506.00002")],
        },
    )
    report = await run_papers(queries, {"keenable": engine}, num_results=5)
    bb = report["engines"]["keenable"]["by_bucket"]
    assert bb["title"]["recall_at_k"] == 1.0
    assert bb["body"]["recall_at_k"] == 0.5
    assert "shallow_index" not in report["engines"]["keenable"]


async def test_misses_classification():
    queries = [_gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001")]
    good = FakeEngine("good", {"q1": [_r("https://arxiv.org/abs/2506.00001")]})
    bad = FakeEngine("bad", {"q1": [_r("https://wrong.com")]})
    report = await run_papers(queries, {"good": good, "bad": bad}, num_results=5)
    assert report["engines"]["bad"]["misses_system_specific"] == 1
    assert report["engines"]["bad"]["misses_universal"] == 0

    only_bad = FakeEngine("bad", {"q1": [_r("https://wrong.com")]})
    report2 = await run_papers(queries, {"bad": only_bad}, num_results=5)
    assert report2["engines"]["bad"]["misses_universal"] == 1
    assert report2["engines"]["bad"]["misses_system_specific"] == 0


class FakeIdConv:
    def __init__(self, mapping):
        self._mapping = mapping
        self.calls = 0

    async def pmc_to_pmid(self, pmcids):
        self.calls += 1
        return {p: self._mapping.get(p) for p in pmcids}


async def test_pmc_resolution_enables_hit():
    queries = [_gold("q1", "title", {"pmid": "999"}, "999")]
    engine = FakeEngine(
        "keenable",
        {"q1": [_r("https://pmc.ncbi.nlm.nih.gov/articles/PMC7654321")]},
    )
    idconv = FakeIdConv({"7654321": "999"})
    report = await run_papers(queries, {"keenable": engine}, num_results=5, idconv=idconv)
    assert idconv.calls == 1
    assert report["engines"]["keenable"]["recall_at_k"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


async def test_ultimate_pools_hits_across_engines():
    queries = [
        _gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001"),
        _gold("q2", "title", {"arxiv": "2506.00002"}, "2506.00002"),
    ]
    a = FakeEngine(
        "a",
        {
            "q1": [_r("https://other.com"), _r("https://arxiv.org/abs/2506.00001")],
            "q2": [_r("https://nope.com")],
        },
    )
    b = FakeEngine("b", {"q1": [_r("https://nope.com")], "q2": {"error": True}})
    report = await run_papers(queries, {"a": a, "b": b}, num_results=5)
    ult = report["engines"]["ultimate"]
    assert ult["recall_at_k"] == 0.5
    assert ult["mrr_at_k"] is None
    assert ult["num_scored"] == 2
    assert ult["latency"] is None
    assert ult["misses_system_specific"] == 0
    assert ult["misses_universal"] == 1
    pq1 = ult["per_query"][0]
    assert pq1["hit_rank"] == 1
    assert pq1["results"][0]["url"] == "https://arxiv.org/abs/2506.00001"
    assert pq1["n_results"] == 3


async def test_ultimate_scores_zero_when_all_engines_fail():
    queries = [_gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001")]
    report = await run_papers(queries, {"e": FakeEngine("e", {"q1": {"error": True}})})
    ult = report["engines"]["ultimate"]
    assert ult["num_scored"] == 1
    assert ult["search_errors"] == 1
    assert ult["recall_at_k"] == 0.0


async def test_no_engines_no_ultimate():
    queries = [_gold("q1", "title", {"arxiv": "2506.00001"}, "2506.00001")]
    report = await run_papers(queries, {}, num_results=5)
    assert report["engines"] == {}
