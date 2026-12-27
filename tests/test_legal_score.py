from needle.legal.score import (
    GoldLegal,
    cfr_in_url,
    extract_dockets,
    extract_legal_ids,
    ids_match,
    norm_citation,
    run_legal,
)
from needle.shared.search import SearchResult
from needle.shared.search import base as search_base


def _r(url: str, title: str = "", snippet: str = "") -> SearchResult:
    return SearchResult(url=url, title=title, snippet=snippet)


def test_norm_citation():
    assert norm_citation("89 F.4th 1188") == "89:f4th:1188"
    assert norm_citation("598 U.S. 471") == "598:us:471"
    assert norm_citation("143 S. Ct. 2028") == "143:sct:2028"
    assert norm_citation("no citation") is None


def test_extract_cluster_and_justia_urls():
    ids = extract_legal_ids(
        _r("https://www.courtlistener.com/opinion/10865557/fresh-mix/"), snippet_chars=500
    )
    assert "10865557" in ids.clusters
    ids = extract_legal_ids(
        _r("https://supreme.justia.com/cases/federal/us/598/471/"), snippet_chars=500
    )
    assert "598:us:471" in ids.cites
    ids = extract_legal_ids(
        _r("https://law.justia.com/cases/federal/appellate-courts/ca9/25-2462/x.html"),
        snippet_chars=500,
    )
    assert "25-2462" in ids.dockets


def test_extract_citation_and_docket_from_text():
    ids = extract_legal_ids(
        _r(
            "https://example.com/x",
            title="Smith v. Jones, 89 F.4th 1188 (9th Cir. 2024)",
            snippet="No. 21-50031 argued before the panel",
        ),
        snippet_chars=500,
    )
    assert "89:f4th:1188" in ids.cites
    assert "21-50031" in ids.dockets


def test_extract_cfr_citations():
    ids = extract_legal_ids(
        _r(
            "https://www.law.cornell.edu/cfr/text/17/240.10b-5",
            snippet="See 21 C.F.R. § 520.1315 for dosage.",
        ),
        snippet_chars=500,
    )
    assert "17:240.10b-5" in ids.cfr
    assert "21:520.1315" in ids.cfr


def test_extract_cfr_from_govinfo_fda_and_findlaw_urls():
    for url, expected in [
        (
            "https://govinfo.gov/link/cfr/17/201?link-type=pdf&sectionnum=101&year=mostrecent",
            "17:201.101",
        ),
        ("https://govinfo.gov/link/cfr/40/86?link-type=pdf&sectionnum=098-10", "40:86.098-10"),
        (
            "https://govinfo.gov/content/pkg/CFR-2024-title17-vol3/pdf/CFR-2024-title17-vol3-sec201-514.pdf",
            "17:201.514",
        ),
        (
            "https://govinfo.gov/content/pkg/CFR-2024-title26-vol11/pdf/CFR-2024-title26-vol11-sec1-902-2.pdf",
            "26:1.902-2",
        ),
        ("https://accessdata.fda.gov/scripts/cdrh/cfdocs/cfCFR/CFRSearch.cfm?fr=16.5", "21:16.5"),
        (
            "https://codes.findlaw.com/cfr/title-26-internal-revenue/cfr-sect-26-1-522-1",
            "26:1.522-1",
        ),
        ("https://codes.findlaw.com/cfr/title-29-labor/cfr-sect-29-4-118", "29:4.118"),
        (
            "https://www.govinfo.gov/content/pkg/CFR-1996-title21-vol8/html/CFR-1996-title21-vol8-sec872-4130.htm",
            "21:872.4130",
        ),
        ("https://faraim.org/faa/far/cfr/title-14/part-65/section-65.70.html", "14:65.70"),
    ]:
        assert extract_legal_ids(_r(url), snippet_chars=500).cfr == {expected}, url
    ids = extract_legal_ids(
        _r("https://govinfo.gov/link/cfr/26/514?link-type=pdf"), snippet_chars=500
    )
    assert ids.cfr == set()


def test_cfr_in_url_reads_mirror_sites():
    for cfr, url in [
        ("26:1.892-4", "https://www.taxnotes.com/research/federal/cfr26/1.892-4"),
        ("26:1.936-10", "https://decipher.legal/cfr/26/1.936-10"),
        ("40:180.455", "https://uscodex.org/cfr/40/180.455"),
        ("40:180.455", "https://lexfed.com/cfr/40/i/e/180/c/180-455"),
        ("29:1926.910", "https://federal.elaws.us/cfr/title29.part1926.section1926.910"),
        (
            "47:87.285",
            "https://www.aerospace.consulting/section/?part=87&section=87.285&title=47",
        ),
    ]:
        assert cfr_in_url(cfr, url), url
    for cfr, url in [
        ("40:180.455", "https://uscodex.org/cfr/40/180.4550"),
        ("40:180.455", "https://uscodex.org/cfr/40/180.455-1"),
        ("40:180.455", "https://uscodex.org/cfr/49/180.455"),
        ("26:1.457-4", "https://www.taxnotes.com/research/federal/cfr26/1.457-4T"),
        ("40:98.65", "http://www.laws9.com/text/40/98/65"),
    ]:
        assert not cfr_in_url(cfr, url), url
    assert not cfr_in_url("21:21.1", "https://www.govinfo.gov/link/cfr/21/1?sectionnum=4")
    assert not cfr_in_url("21:21.1", "https://example.org/cfr/21/1")
    gold = GoldLegal(text="q", case_key="1", bucket="code", syntax="plain", cfr="26:1.613A-4")
    url = "https://codes.findlaw.com/cfr/title-26-internal-revenue/cfr-sect-26-1-613a-4/"
    assert ids_match(gold, extract_legal_ids(_r(url), snippet_chars=500), result_text="")


async def test_run_legal_credits_and_records_mirror_cfr():
    gold = [GoldLegal(text="q", case_key="1", bucket="code", syntax="plain", cfr="40:180.455")]
    mirror = _r("https://uscodex.org/cfr/40/180.455")
    report = await run_legal(gold, {"e": FakeEngine([mirror])})
    pq = report["engines"]["e"]["per_query"][0]
    assert pq["hit_rank"] == 1
    assert pq["results"][0]["ids"] == {"cfr": ["40:180.455"]}

    gold = [GoldLegal(text="q", case_key="1", bucket="code", syntax="plain", cfr="21:21.1")]
    govinfo = _r("https://www.govinfo.gov/link/cfr/21/1?sectionnum=4")
    report = await run_legal(gold, {"e": FakeEngine([govinfo])})
    pq = report["engines"]["e"]["per_query"][0]
    assert pq["hit_rank"] is None
    assert pq["results"][0]["ids"] == {"cfr": ["21:1.4"]}


async def test_run_legal_credits_copies_of_the_gold_rule():
    gold = [
        GoldLegal(
            text="q",
            case_key="12:226.46",
            bucket="code",
            syntax="plain",
            cfr="12:226.46",
            cfr_copies=("12:1026.46",),
        )
    ]
    cornell = _r("https://www.law.cornell.edu/cfr/text/12/1026.46")
    mirror = _r("https://uscodex.org/cfr/12/1026.46")
    other = _r("https://www.law.cornell.edu/cfr/text/12/1026.48")
    report = await run_legal(gold, {"a": FakeEngine([other, cornell]), "b": FakeEngine([mirror])})
    assert report["engines"]["a"]["per_query"][0]["hit_rank"] == 2
    assert report["engines"]["b"]["per_query"][0]["hit_rank"] == 1


def test_extract_dockets_normalizes_year_padding_and_suffix():
    for text, expected in [
        ("### 2025-1075\n### Decided: December 01, 2025", "25-1075"),
        ("CAUSAM ENTERPRISES v. ECOBEE 2024-1958.", "24-1958"),
        ("No. 24-01958 (Fed. Cir. 2025)", "24-1958"),
        ("https://ca1.uscourts.gov/sites/ca1/files/opnfiles/24-1350P-01A.pdf", "24-1350"),
        ("https://www.ca1.uscourts.gov/sites/ca1/files/opnfiles/23-2011P2-01A.pdf", "23-2011"),
        ("https://ww3.ca2.uscourts.gov/decisions/OPN/22-1600_opn.pdf", "22-1600"),
    ]:
        assert expected in extract_dockets(text), text
    assert extract_dockets("decided 2025-01-27") == {"01-27"}
    assert extract_dockets("No. 25-9490") == {"25-9490"}
    assert extract_dockets("No. 2024-00042") == extract_dockets("No. 24-42") == {"24-42"}
    assert extract_dockets("Smith, No. 2024-001958") == {"24-1958"}
    assert extract_dockets("Smith exhibit 24-1350B2") == set()


def test_docket_match_requires_party_token():
    gold = GoldLegal(
        text="q",
        case_key="1",
        bucket="caselaw",
        syntax="plain",
        docket="25-2462",
        party_tokens=("pisanelli",),
    )
    result = _r("https://example.com", snippet="Docket No. 25-2462 Pisanelli Bice appeal")
    found = extract_legal_ids(result, snippet_chars=500)
    assert ids_match(gold, found, result_text="docket no. 25-2462 pisanelli bice appeal")
    assert not ids_match(gold, found, result_text="docket no. 25-2462 something unrelated")
    assert not ids_match(gold, found, result_text="docket no. 25-2462 pisanellian appeal")


class FakeEngine:
    def __init__(self, results, error=None):
        self._results = results
        self._error = error
        self.latencies_ms = [10.0]
        self.reconnects = 0

    async def search(self, query, *, num_results=10):
        if self._error is not None:
            return None, self._error
        return self._results, None

    async def aclose(self):
        pass


GOLD = [
    GoldLegal(
        text="fresh mix v pisanelli bice ninth circuit",
        case_key="10865557",
        bucket="caselaw",
        syntax="plain",
        cluster="10865557",
        docket="25-2462",
        party_tokens=("pisanelli",),
        court="ca9",
    ),
    GoldLegal(
        text='securities fraud "artifice to defraud" site:law.cornell.edu',
        case_key="17:240.10b-5",
        bucket="code",
        syntax="site",
        cfr="17:240.10b-5",
    ),
]


async def test_run_legal_scores_hits_and_breakdowns():
    hit_case = _r("https://www.courtlistener.com/opinion/10865557/fresh-mix/")
    hit_code = _r("https://www.law.cornell.edu/cfr/text/17/240.10b-5")
    report = await run_legal(
        GOLD, {"good": FakeEngine([hit_case, hit_code]), "empty": FakeEngine([])}
    )
    good = report["engines"]["good"]
    assert good["recall_at_k"] == 1.0
    first, second = good["per_query"][0]["results"]
    assert first["matched"] is True and first["snippet"] == ""
    assert second["matched"] is False
    assert good["by_bucket"]["caselaw"]["recall_at_k"] == 1.0
    assert good["by_syntax"]["site"]["recall_at_k"] == 1.0
    assert good["by_court"]["ca9"]["n"] == 1
    empty = report["engines"]["empty"]
    assert empty["recall_at_k"] == 0.0
    assert empty["misses_system_specific"] == 2
    assert empty["misses_universal"] == 0


async def test_run_legal_classifies_misses():
    hit = _r("https://www.courtlistener.com/opinion/10865557/fresh-mix/")
    other = _r("https://example.com/nothing", snippet="irrelevant")
    report = await run_legal([GOLD[0]], {"good": FakeEngine([hit]), "bad": FakeEngine([other])})
    assert report["engines"]["bad"]["misses_system_specific"] == 1
    errored = await run_legal([GOLD[0]], {"err": FakeEngine([], error={"error_type": "http"})})
    assert errored["engines"]["err"]["num_scored"] == 1
    assert errored["engines"]["err"]["search_errors"] == 1
    assert errored["engines"]["err"]["recall_at_k"] == 0.0


async def test_run_legal_ultimate_row():
    hit = _r("https://www.courtlistener.com/opinion/10865557/fresh-mix/")
    report = await run_legal(
        [GOLD[0]],
        {"good": FakeEngine([hit]), "bad": FakeEngine([_r("https://example.com/x")])},
    )
    ult = report["engines"]["ultimate"]
    assert ult["recall_at_k"] == 1.0
    assert ult["mrr_at_k"] is None
    pq = ult["per_query"][0]
    assert pq["hit_rank"] == 1
    assert pq["results"][0]["url"] == hit.url
    assert pq["n_results"] == 2


async def test_run_legal_reports_when_each_engine_was_queried(monkeypatch):
    stamps = iter(["2026-07-01T00:00:01.000Z", "2026-07-01T00:00:02.000Z"])
    monkeypatch.setattr("needle.shared.search.base.utc_stamp", lambda: next(stamps))

    class StampedEngine(FakeEngine):
        async def search(self, query, *, num_results=10):
            search_base.note_request_time()
            return await super().search(query, num_results=num_results)

    report = await run_legal(GOLD[:1], {"a": StampedEngine([]), "b": StampedEngine([])})
    assert report["engines"]["a"]["per_query"][0]["queried_at"] == "2026-07-01T00:00:01.000Z"
    assert report["engines"]["b"]["per_query"][0]["queried_at"] == "2026-07-01T00:00:02.000Z"
    assert report["engines"]["ultimate"]["per_query"][0]["queried_at"] is None


def test_docket_match_handles_suffix_and_list():
    snippet = "No. 25-949 Fresh Mix v. Pisanelli"
    found = extract_legal_ids(_r("https://example.com", snippet=snippet), snippet_chars=500)
    for docket, expected in [
        ("25-949(L)", True),
        ("25-977; 25-949", True),
        ("25-949 (L)", True),
        ("25  - 949", True),
        ("25\t–\t949", True),
        ("25-9490(L)", False),
    ]:
        gold = GoldLegal(
            text="q",
            case_key="1",
            bucket="caselaw",
            syntax="plain",
            docket=docket,
            party_tokens=("pisanelli",),
        )
        assert ids_match(gold, found, result_text=snippet.lower()) is expected, docket
