from datetime import UTC, datetime

import pytest

from needle.finance.generate import run_generate
from needle.finance.models import Filing, display_name
from needle.finance.projection import filingdoc_query_ok, full_text_query

HOUR = datetime(2026, 7, 2, 14, tzinfo=UTC)


def _stmt(value, qualifiers=None, rank="normal"):
    return {
        "mainsnak": {"datavalue": {"value": value}},
        "qualifiers": qualifiers or {},
        "rank": rank,
    }


def _time_qual(pcode, time):
    return {pcode: [{"datavalue": {"value": {"time": time}}}]}


NVDA_CLAIMS = {
    "P169": [_stmt({"id": "Q_CEO"}, qualifiers=_time_qual("P580", "+1993-01-01T00:00:00Z"))],
    "P571": [_stmt({"time": "+1993-04-05T00:00:00Z"})],
    "P856": [_stmt("https://www.nvidia.com/")],
    "P1128": [_stmt({"amount": "+36000"}, qualifiers=_time_qual("P585", "+2026-01-26T00:00:00Z"))],
    "P1278": [_stmt("549300MLUDYVRQOOXS22")],
}

LABELS = {
    "Q1": ("NVIDIA", ["Nvidia Corporation"]),
    "Q_CEO": ("Jensen Huang", ["Jen-Hsun Huang"]),
    "Q30": ("United States of America", ["USA", "US"]),
}


class FakeWikidata:
    def __init__(self, qids=None, claims=None, ceos=None):
        self.qids = qids or {}
        self.claims = claims or {}
        self.ceos = ceos or []

    async def resolve(self, name):
        return self.qids.get(name)

    async def entity(self, qid):
        return self.claims.get(qid, {})

    async def wikipedia_ceos(self, qid):
        return self.ceos

    async def country_qid(self, claims):
        return "Q30" if claims else None

    async def labels_and_aliases(self, ids):
        return {q: LABELS[q] for q in ids if q in LABELS}


class FakeSec:
    def __init__(self, facts=None):
        self.facts = facts or {}

    async def companyfacts(self, cik):
        return self.facts.get(cik)


class FakeGleif:
    def __init__(self, by_name="GLEIF_LEI_00000000000X", current=True):
        self.by_name = by_name
        self.current = current

    async def lei_by_name(self, name):
        return self.by_name

    async def lei_is_current(self, lei_code, legal_name):
        return self.current


NVDA_SEED = {"ticker": "NVDA", "title": "NVIDIA Corp", "cik": 1045810}


def test_display_name():
    assert display_name("NVIDIA CORP") == "nvidia"
    assert display_name("Amazon.com, Inc.") == "amazon.com"
    assert display_name("AMAZON COM INC") == "amazon com"
    assert display_name("Salesforce, Inc.") == "salesforce"
    assert display_name("BERKSHIRE HATHAWAY INC") == "berkshire hathaway"
    assert display_name("JPMORGAN CHASE & CO") == "jpmorgan chase"
    assert display_name("ELI LILLY & Co") == "eli lilly"
    assert display_name("JOHNSON & JOHNSON") == "johnson & johnson"
    assert display_name("APPLIED MATERIALS INC /DE") == "applied materials"
    assert display_name("BANK OF AMERICA CORP /DE/") == "bank of america"
    assert display_name("Q2 Holdings, Inc.") == "q2 holdings"
    assert display_name("On Holding AG") == "on holding"
    assert display_name("Nu Holdings Ltd.") == "nu holdings"
    assert display_name("KE Holdings Inc.") == "ke holdings"
    assert display_name("BP PLC") == "bp"
    assert display_name("3M CO") == "3m"
    assert display_name("The Limited, Inc.") == "the limited, inc."


async def test_finance_rows_fields_and_gold():
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    by_field = {r["gold"]["field"]: r for r in rows if r["query_origin"]["bucket"] == "finance"}
    assert set(by_field) == {
        "ceo",
        "ceo_since",
        "ceo_company",
        "founded_year",
        "hq_country",
        "website",
        "employees",
        "lei",
        "ticker",
    }
    assert by_field["ceo"]["query_text"] == "nvidia ceo"
    assert by_field["ceo"]["gold"]["value"] == "Jensen Huang"
    assert by_field["ceo"]["gold"]["aliases"] == ["Jen-Hsun Huang"]
    assert by_field["ceo_since"]["query_text"] == "when did jensen huang become ceo of nvidia"
    assert by_field["ceo_since"]["gold"]["value"] == 1993
    assert by_field["ceo_company"]["query_text"] == "which company is jensen huang the ceo of"
    assert by_field["ceo_company"]["gold"]["value"] == "NVIDIA"
    assert by_field["ceo_company"]["gold"]["aliases"] == ["Nvidia Corporation"]
    assert by_field["founded_year"]["gold"]["value"] == 1993
    assert by_field["hq_country"]["gold"]["value"] == "United States of America"
    assert by_field["website"]["gold"]["value"] == "nvidia.com"
    assert by_field["employees"]["gold"]["value"] == 36000
    assert by_field["lei"]["gold"]["value"] == "549300MLUDYVRQOOXS22"
    assert by_field["ticker"]["gold"]["value"] == "NVDA"
    nl_by_field = {
        r["gold"]["field"]: r for r in rows if r["query_origin"]["bucket"] == "finance_nl"
    }
    assert set(nl_by_field) == {
        "ceo",
        "founded_year",
        "hq_country",
        "website",
        "employees",
        "lei",
        "ticker",
    }
    assert nl_by_field["ceo"]["query_text"] == "who is the ceo of nvidia"
    assert nl_by_field["ceo"]["gold"] == by_field["ceo"]["gold"]
    assert nl_by_field["employees"]["query_text"] == "how many people work at nvidia"
    origin = by_field["ceo"]["query_origin"]
    assert origin["bucket"] == "finance"
    assert origin["subcategory"] == "finance_ceo"
    assert origin["provenance"]["qid"] == "Q1"
    assert stats.companies == 1 and stats.resolved == 1 and stats.rows == len(rows)


@pytest.mark.parametrize(
    ("ceos", "kept", "dropped", "unchecked"),
    [
        (["Someone Else"], False, 1, 0),
        (["Someone Else", "Jensen Huang"], True, 0, 0),
        (["Jen-Hsun Huang"], True, 0, 0),
        ([], True, 0, 1),
    ],
)
async def test_ceo_fields_need_wikipedia_agreement(ceos, kept, dropped, unchecked):
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS}, ceos=ceos)
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    fields = {r["gold"]["field"] for r in rows}
    ceo_fields = {"ceo", "ceo_since", "ceo_company"}
    assert fields & ceo_fields == (ceo_fields if kept else set())
    assert {"founded_year", "website", "ticker"} <= fields
    assert (stats.ceo_dropped, stats.ceo_unchecked) == (dropped, unchecked)


@pytest.mark.parametrize(
    ("wikidata_name", "wikipedia_name", "same"),
    [
        ("Joseph E. Creed", "Joe Creed", True),
        ("Ramon Laguarta", "Ramón Laguarta", True),
        ("Junichi Hanzawa", "Jun'ichi Hanzawa", True),
        ("Earl C. Austin Jr.", "Earl Austin", True),
        ("Earl C. Austin Jr.", "Edward Jones Jr.", False),
        ("Andy O’Brien", "Andy O'Brien", True),
        ("Noh-Jung Kwak", "Kwak Noh-jung", True),
        ("Sam Smith", "Alice Smith", False),
        ("Andy O’Brien", "Alice Brien", False),
        ("Noh-Jung Kwak", "Kwak, Noh-jung", True),
        ("An Wang", "An Wang", True),
        ("Motoyuki Ii", "Motoyuki Matsuda", False),
        ("Kenichiro Yoshida", "Hiroki Totoki", False),
        ("James Quincey", "Henrique Braun", False),
        ("Brian Roberts", "Ann Roberts", False),
    ],
)
async def test_ceo_check_allows_spelling_differences(
    monkeypatch, wikidata_name, wikipedia_name, same
):
    monkeypatch.setitem(LABELS, "Q_CEO", (wikidata_name, []))
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS}, ceos=[wikipedia_name])
    rows, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert ("ceo" in {r["gold"]["field"] for r in rows}) is same


@pytest.mark.parametrize("ceos", [["J. Roe"], ["Jane", "Roe"]])
async def test_dropped_ceo_log_leaves_out_listed_names(monkeypatch, capsys, ceos):
    monkeypatch.setenv("REDACT_NAMES", "Jane Roe | J. Roe")
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS}, ceos=ceos)
    _, stats = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert stats.ceo_dropped == 1
    assert "Roe" not in capsys.readouterr().err


async def test_rows_are_deterministic_for_same_hour():
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    kwargs = {
        "wikidata": wd,
        "sec": None,
        "gleif": None,
        "suites": ("finance",),
        "hour_ts": HOUR,
        "min_employee_year": 2025,
    }
    rows1, _ = await run_generate([NVDA_SEED], **kwargs)
    rows2, _ = await run_generate([NVDA_SEED], **kwargs)
    assert rows1 == rows2
    assert all(r["query_id"].endswith("_2026-07-02T14") for r in rows1)


async def test_stale_employees_omitted():
    claims = dict(NVDA_CLAIMS)
    claims["P1128"] = [
        _stmt({"amount": "+22000"}, qualifiers=_time_qual("P585", "+2021-01-01T00:00:00Z"))
    ]
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": claims})
    rows, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert "employees" not in {r["gold"]["field"] for r in rows}


async def test_unresolved_company_dropped_by_min_fields():
    wd = FakeWikidata()
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert rows == [] and stats.resolved == 0


async def test_single_letter_ticker_skipped():
    wd = FakeWikidata(qids={"Agilent Technologies Inc": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    rows, _ = await run_generate(
        [{"ticker": "A", "title": "Agilent Technologies Inc", "cik": 1090872}],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    fields = {r["gold"]["field"] for r in rows}
    assert fields and "ticker" not in fields


async def test_resolve_uses_title_without_state_markers():
    wd = FakeWikidata(qids={"APPLIED MATERIALS INC": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    rows, stats = await run_generate(
        [{"ticker": "AMAT", "title": "APPLIED MATERIALS INC /DE", "cik": 6951}],
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert stats.resolved == 1
    assert rows[0]["query_text"].startswith("applied materials ")


async def test_state_code_joined_to_the_title_is_dropped_from_lookup_and_query():
    titles = {
        "QUALCOMM INC/DE": ("QUALCOMM INC", "qualcomm"),
        "PROGRESSIVE CORP/OH/": ("PROGRESSIVE CORP", "progressive"),
        "US BANCORP \\DE\\": ("US BANCORP", "us bancorp"),
        "VERTEX PHARMACEUTICALS INC / MA": (
            "VERTEX PHARMACEUTICALS INC",
            "vertex pharmaceuticals",
        ),
    }
    for title, (lookup_name, query_name) in titles.items():
        rows, stats = await run_generate(
            [{"ticker": "TICK", "title": title, "cik": 1}],
            wikidata=FakeWikidata(qids={lookup_name: "Q1"}, claims={"Q1": NVDA_CLAIMS}),
            sec=None,
            gleif=None,
            suites=("finance",),
            hour_ts=HOUR,
            min_employee_year=2025,
        )
        assert stats.resolved == 1
        assert f"{query_name} ceo" in {r["query_text"] for r in rows}


def test_display_name_keeps_slashes_that_are_not_state_codes():
    assert display_name("Pandora A/S") == "pandora a/s"
    assert display_name("CULLEN/FROST BANKERS, INC.") == "cullen/frost bankers"
    assert display_name("Siemens Energy AG/ADR") == "siemens energy ag/adr"


async def test_gleif_backfills_missing_lei():
    claims = {k: v for k, v in NVDA_CLAIMS.items() if k != "P1278"}
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": claims})
    rows, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=FakeGleif(),
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    lei_rows = [r for r in rows if r["gold"]["field"] == "lei"]
    assert lei_rows[0]["gold"]["value"] == "GLEIF_LEI_00000000000X"
    assert lei_rows[0]["query_origin"]["provenance"]["registry"] == "gleif"


async def test_gleif_keeps_validated_wikidata_lei_and_replaces_or_drops_stale():
    wd = FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    # Validated Wikidata LEI is preserved even when GLEIF has a name-match candidate.
    rows_valid, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=FakeGleif(by_name="OTHER_HOMONYM_LEI_00", current=True),
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    lei_valid = [r for r in rows_valid if r["gold"]["field"] == "lei"]
    assert lei_valid[0]["gold"]["value"] == "549300MLUDYVRQOOXS22"
    assert lei_valid[0]["query_origin"]["provenance"]["registry"] == "wikidata"

    # Confirmed stale Wikidata LEI is replaced by unambiguous GLEIF name match.
    rows_replaced, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=FakeGleif(by_name="FRESH_GLEIF_LEI_0000", current=False),
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    lei_replaced = [r for r in rows_replaced if r["gold"]["field"] == "lei"]
    assert lei_replaced[0]["gold"]["value"] == "FRESH_GLEIF_LEI_0000"
    assert lei_replaced[0]["query_origin"]["provenance"]["registry"] == "gleif"

    # Confirmed stale Wikidata LEI with no unambiguous GLEIF match is dropped.
    rows_lapsed, _ = await run_generate(
        [NVDA_SEED],
        wikidata=wd,
        sec=None,
        gleif=FakeGleif(by_name=None, current=False),
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert "lei" not in {r["gold"]["field"] for r in rows_lapsed}


async def test_failed_lei_check_prefers_the_name_lookup_and_falls_back_to_wikidata():
    cases = {
        "FRESH_GLEIF_LEI_0000": ("FRESH_GLEIF_LEI_0000", "gleif"),
        None: ("549300MLUDYVRQOOXS22", "wikidata"),
    }
    for by_name, expected in cases.items():
        rows, _ = await run_generate(
            [NVDA_SEED],
            wikidata=FakeWikidata(qids={"NVIDIA Corp": "Q1"}, claims={"Q1": NVDA_CLAIMS}),
            sec=None,
            gleif=FakeGleif(by_name=by_name, current=None),
            suites=("finance",),
            hour_ts=HOUR,
            min_employee_year=2025,
        )
        lei_row = next(r for r in rows if r["gold"]["field"] == "lei")
        registry = lei_row["query_origin"]["provenance"]["registry"]
        assert (lei_row["gold"]["value"], registry) == expected


async def test_seed_deduped_by_title():
    wd = FakeWikidata(qids={"Alphabet Inc.": "Q1"}, claims={"Q1": NVDA_CLAIMS})
    seed = [
        {"ticker": "GOOGL", "title": "Alphabet Inc.", "cik": 1652044},
        {"ticker": "GOOG", "title": "Alphabet Inc.", "cik": 1652044},
    ]
    rows, stats = await run_generate(
        seed,
        wikidata=wd,
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert stats.companies == 1
    tickers = [
        r["gold"]["value"]
        for r in rows
        if r["gold"]["field"] == "ticker" and r["query_origin"]["bucket"] == "finance"
    ]
    assert tickers == ["GOOGL"]


def _q_facts(concepts):
    return {
        name: {
            "units": {
                unit: [
                    {
                        "form": "10-Q",
                        "fp": "Q1",
                        "start": "2026-01-01",
                        "end": "2026-03-31",
                        "val": val,
                        "fy": 2026,
                    }
                ]
            }
        }
        for name, (unit, val) in concepts.items()
    }


async def test_filings_rows_quarterly_facts_and_syntax():
    facts = _q_facts(
        {
            "NetIncomeLoss": ("USD", 16599000000),
            "OperatingIncomeLoss": ("USD", 18000000000),
            "EarningsPerShareDiluted": ("USD/shares", 1.05),
        }
    )
    sec = FakeSec(facts={1045810: facts})
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=None,
        sec=sec,
        gleif=None,
        suites=("filings",),
        hour_ts=HOUR,
        now=HOUR,
        min_employee_year=2025,
        max_companies=3,
        fields=("net_income", "operating_income", "eps_diluted"),
        per_company=6,
    )
    assert stats.filings_rows == len(rows) >= 1
    r = rows[0]
    assert r["query_origin"]["bucket"] == "filings"
    assert r["query_origin"]["syntax"] in ("plain", "quoted")
    assert r["gold"]["tier"] == "mega"
    assert "q1 fiscal 2026" in r["query_text"]
    assert {row["gold"]["field"] for row in rows} <= {
        "net_income",
        "operating_income",
        "eps_diluted",
    }


async def test_filings_missing_facts_counted():
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=None,
        sec=FakeSec(facts={}),
        gleif=None,
        suites=("filings",),
        hour_ts=HOUR,
        now=HOUR,
        min_employee_year=2025,
        max_companies=3,
    )
    assert rows == [] and stats.facts_missing >= 1


class FakeEdgar:
    def __init__(self, filings, text, full_text_hits=frozenset()):
        self._filings = filings
        self._text = text
        self._full_text_hits = full_text_hits
        self.full_text_calls = []

    async def filings(self, cik, *, forms, limit=40):
        return self._filings

    async def document_text(self, filing):
        return self._text

    async def full_text_filings(self, terms, cik, *, start, end):
        self.full_text_calls.append((terms, cik, start, end))
        return self._full_text_hits


class FakeLLM:
    def __init__(self, reply):
        self._reply = reply

    async def complete(self, prompt, **kwargs):
        return self._reply, None


async def test_filingdoc_rows_exact_id_gold():
    edgar = FakeEdgar(
        [
            {
                "adsh": "0000004977-25-000067",
                "form": "8-K",
                "filed": "2026-02-01",
                "primary_doc": "x.htm",
            }
        ],
        "x" * 4000 + " video presentation of results",
    )
    llm = FakeLLM('aflac "video presentation" 8-K')
    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=None,
        sec=None,
        gleif=None,
        edgar=edgar,
        llm=llm,
        suites=("filingdoc",),
        hour_ts=HOUR,
        now=HOUR,
        min_employee_year=2025,
        max_companies=3,
        filingdoc_target=1,
    )
    assert stats.filingdoc_rows == 1
    r = rows[0]
    assert r["query_origin"]["bucket"] == "filingdoc"
    assert r["gold"]["field"] == "filing"
    assert r["gold"]["field_type"] == "exact_id"
    assert r["gold"]["value"] == "000000497725000067"
    assert r["gold"]["aliases"] == ["0000004977-25-000067"]


def test_filingdoc_query_ok_rejects_xbrl_names_anywhere_in_the_query():
    filing = Filing(
        cik=59478,
        company="LILLY ELI & CO",
        ticker="LLY",
        form="10-Q",
        adsh="0000059478-25-000204",
        filed="2025-08-07",
        primary_doc="x.htm",
    )
    text = "net product revenue grew for nonMember plans on the XAxis chart"
    for query in (
        'Eli Lilly lly:MounjaroMember "net product revenue"',
        'Eli Lilly us-gaap:Revenues "net product revenue"',
        'Eli Lilly SeniorNotesMember "net product revenue"',
    ):
        assert not filingdoc_query_ok(query, filing=filing, text=text), query
    for query in (
        'Eli Lilly "net product revenue" nonMember',
        'Eli Lilly "net product revenue" XAxis',
        'Eli Lilly "net product revenue" site:sec.gov',
    ):
        assert filingdoc_query_ok(query, filing=filing, text=text), query


def test_full_text_query_keeps_span_and_terms_outside_the_company_name():
    assert (
        full_text_query(
            'JPMorgan Chase "net income of $15.3 billion" – Q3 “results”', "JPMORGAN CHASE & CO"
        )
        == '"net income of $15.3 billion" "Q3" "results"'
    )
    assert full_text_query(
        'AT&T "£550,000,000 aggregate principal amount" Notes 2052', "AT&T Inc."
    ) == ('"£550,000,000 aggregate principal amount" "Notes" "2052"')


AFLAC_FILING = {
    "adsh": "0000004977-25-000067",
    "form": "8-K",
    "filed": "2026-02-01",
    "primary_doc": "x.htm",
}


async def _filingdoc_run(edgar, reply='NVIDIA "video presentation" results 8-K'):
    return await run_generate(
        [NVDA_SEED],
        wikidata=None,
        sec=None,
        gleif=None,
        edgar=edgar,
        llm=FakeLLM(reply),
        suites=("filingdoc",),
        hour_ts=HOUR,
        now=HOUR,
        min_employee_year=2025,
        max_companies=3,
        filingdoc_target=1,
    )


async def test_filingdoc_gold_adds_same_event_filings_holding_every_query_term():
    edgar = FakeEdgar(
        [AFLAC_FILING],
        "x" * 4000 + " video presentation of results",
        full_text_hits={"0000004977-25-000067", "0000004977-25-000071"},
    )
    rows, stats = await _filingdoc_run(edgar)
    assert rows[0]["gold"]["aliases"] == ["0000004977-25-000067", "0000004977-25-000071"]
    assert stats.doc_aliased == 1
    assert edgar.full_text_calls == [
        ('"video presentation" "results" "8-K"', NVDA_SEED["cik"], "2025-12-18", "2026-03-18")
    ]


async def test_filingdoc_adds_no_aliases_when_gold_misses_the_full_text_search():
    edgar = FakeEdgar(
        [AFLAC_FILING],
        "x" * 4000 + " video presentation of results",
        full_text_hits={"0000004977-25-000071"},
    )
    rows, stats = await _filingdoc_run(edgar)
    assert rows[0]["gold"]["aliases"] == ["0000004977-25-000067"]
    assert stats.doc_aliased == 0 and stats.doc_lookup_failed == 0


async def test_filingdoc_counts_failed_alias_lookups():
    edgar = FakeEdgar(
        [AFLAC_FILING], "x" * 4000 + " video presentation of results", full_text_hits=None
    )
    rows, stats = await _filingdoc_run(edgar)
    assert rows[0]["gold"]["aliases"] == ["0000004977-25-000067"]
    assert stats.doc_lookup_failed == 1


async def test_filingdoc_skips_alias_lookup_for_rejected_queries():
    edgar = FakeEdgar([AFLAC_FILING], "x" * 4000 + " video presentation of results")
    rows, stats = await _filingdoc_run(edgar, reply="no quotes here at all")
    assert rows == [] and stats.doc_rejected == 1
    assert edgar.full_text_calls == []


async def test_company_exception_counted_not_raised():
    class BoomWikidata(FakeWikidata):
        async def resolve(self, name):
            raise RuntimeError("boom")

    rows, stats = await run_generate(
        [NVDA_SEED],
        wikidata=BoomWikidata(),
        sec=None,
        gleif=None,
        suites=("finance",),
        hour_ts=HOUR,
        min_employee_year=2025,
    )
    assert rows == [] and stats.errors == 1
