from datetime import date

import pytest

from needle.finance.registries import (
    GleifClient,
    SecClient,
    WikidataClient,
    _in_effect,
    current_ceo,
    employees,
    founded_years,
    infobox_ceos,
    lei,
    website,
)


def _stmt(value, qualifiers=None, rank="normal"):
    return {
        "mainsnak": {"datavalue": {"value": value}},
        "qualifiers": qualifiers or {},
        "rank": rank,
    }


def _time_qual(pcode, time):
    return {pcode: [{"datavalue": {"value": {"time": time}}}]}


def test_current_ceo_skips_ended_and_prefers_latest_start():
    claims = {
        "P169": [
            _stmt({"id": "Q_OLD"}, qualifiers=_time_qual("P582", "+2020-01-01T00:00:00Z")),
            _stmt({"id": "Q_NEW"}, qualifiers=_time_qual("P580", "+2023-02-01T00:00:00Z")),
            _stmt({"id": "Q_MID"}, qualifiers=_time_qual("P580", "+2019-02-01T00:00:00Z")),
        ]
    }
    assert current_ceo(claims) == ("Q_NEW", 2023)


def test_current_ceo_preferred_rank_wins():
    claims = {
        "P169": [
            _stmt({"id": "Q_A"}, qualifiers=_time_qual("P580", "+2024-01-01T00:00:00Z")),
            _stmt({"id": "Q_B"}, rank="preferred"),
        ]
    }
    assert current_ceo(claims) == ("Q_B", None)
    assert current_ceo({}) == (None, None)


def test_current_ceo_skips_deprecated_rank():
    claims = {
        "P169": [
            _stmt(
                {"id": "Q_WRONG"},
                qualifiers=_time_qual("P580", "+2025-01-01T00:00:00Z"),
                rank="deprecated",
            ),
            _stmt({"id": "Q_RIGHT"}, qualifiers=_time_qual("P580", "+2020-01-01T00:00:00Z")),
        ]
    }
    assert current_ceo(claims) == ("Q_RIGHT", 2020)


def test_current_ceo_needs_start_dates_without_preferred_rank():
    assert current_ceo({"P169": [_stmt({"id": "Q_NIXON"})]}) == (None, None)
    claims = {
        "P169": [
            _stmt({"id": "Q_OLD"}, qualifiers=_time_qual("P580", "+2001-01-01T00:00:00Z")),
            _stmt({"id": "Q_UNDATED"}),
        ]
    }
    assert current_ceo(claims) == (None, None)


def test_scalar_extractors_skip_deprecated_and_ended_and_prefer_preferred():
    claims = {
        "P571": [
            _stmt({"time": "+2008-07-17T00:00:00Z"}),
            _stmt({"time": "+1935-00-00T00:00:00Z"}),
            _stmt({"time": "+1935-00-00T00:00:00Z"}),
            _stmt({"time": "+1900-00-00T00:00:00Z"}, rank="deprecated"),
        ],
        "P856": [
            _stmt("http://www.bhpbilliton.com", rank="deprecated"),
            _stmt("http://old.example.com", qualifiers=_time_qual("P582", "+2020-01-01T00:00:00Z")),
            _stmt("https://www.bhp.com/"),
        ],
        "P1278": [_stmt("8945002PAZHZLBGKGF02"), _stmt("5299003QR1WT0EF88V51", rank="preferred")],
    }
    assert founded_years(claims) == [2008, 1935]
    assert website(claims) == "https://www.bhp.com/"
    assert lei(claims) == "5299003QR1WT0EF88V51"


def test_future_end_date_keeps_statement_current():
    claims = {
        "P856": [
            _stmt("https://www.other.com/"),
            _stmt(
                "https://www.current.com/",
                qualifiers=_time_qual("P582", "+2999-01-00T00:00:00Z"),
                rank="preferred",
            ),
        ]
    }
    assert website(claims) == "https://www.current.com/"


def test_current_ceo_skips_successor_before_start():
    claims = {
        "P169": [
            _stmt({"id": "Q_INCUMBENT"}, qualifiers=_time_qual("P580", "+2022-01-01T00:00:00Z")),
            _stmt(
                {"id": "Q_SUCCESSOR"},
                qualifiers={
                    **_time_qual("P580", "+2999-01-01T00:00:00Z"),
                    **_time_qual("P582", "+3005-01-01T00:00:00Z"),
                },
            ),
        ]
    }
    assert current_ceo(claims) == ("Q_INCUMBENT", 2022)


def test_imprecise_end_date_lasts_to_end_of_period():
    def ends(time, precision):
        q = {"datavalue": {"value": {"time": time, "precision": precision}}}
        return _stmt("x", qualifiers={"P582": [q]})

    month_end = ends("+2027-06-00T00:00:00Z", 10)
    assert _in_effect(month_end, date(2027, 6, 30))
    assert not _in_effect(month_end, date(2027, 7, 1))
    year_end = ends("+2027-00-00T00:00:00Z", 9)
    assert _in_effect(year_end, date(2027, 12, 31))
    assert not _in_effect(year_end, date(2028, 1, 1))
    decade_end = ends("+2020-00-00T00:00:00Z", 8)
    assert _in_effect(decade_end, date(2029, 12, 31))
    assert not _in_effect(decade_end, date(2030, 1, 1))
    assert not _in_effect(_stmt("x", qualifiers={"P582": [{}]}), date(2027, 1, 1))
    unknown_end = _stmt("x", qualifiers={"P582": [{"snaktype": "somevalue"}]})
    assert not _in_effect(unknown_end, date(2027, 1, 1))
    open_end = _stmt("x", qualifiers={"P582": [{"snaktype": "novalue"}]})
    assert _in_effect(open_end, date(2027, 1, 1))


def test_malformed_end_date_does_not_block_alternatives():
    claims = {
        "P856": [
            _stmt("https://www.bad.com/", qualifiers=_time_qual("P582", "+2023-02-29T00:00:00Z")),
            _stmt("https://www.good.com/"),
        ]
    }
    assert website(claims) == "https://www.good.com/"


def test_scalar_extractors():
    claims = {
        "P571": [_stmt({"time": "+1993-04-05T00:00:00Z"})],
        "P856": [_stmt("https://www.nvidia.com/")],
        "P1278": [_stmt("549300MLUDYVRQOOXS22")],
        "P1128": [
            _stmt({"amount": "+22473"}, qualifiers=_time_qual("P585", "+2021-01-01T00:00:00Z")),
            _stmt({"amount": "+36000"}, qualifiers=_time_qual("P585", "+2026-01-26T00:00:00Z")),
        ],
    }
    assert founded_years(claims) == [1993]
    assert website(claims) == "https://www.nvidia.com/"
    assert lei(claims) == "549300MLUDYVRQOOXS22"
    assert employees(claims) == (36000, 2026)


def _canned(payloads):
    calls = []

    async def fake(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return payloads.pop(0), None

    return fake, calls


async def test_sec_tickers_parses_and_caches(monkeypatch):
    c = SecClient()
    payload = {
        "0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."},
        "1": {"cik_str": 0, "ticker": "", "title": "No Ticker Co"},
        "2": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    }
    fake, calls = _canned([payload])
    monkeypatch.setattr(c, "_request_json", fake)
    rows = await c.tickers()
    assert rows == [
        {"ticker": "AAPL", "title": "Apple Inc.", "cik": 320193},
        {"ticker": "NVDA", "title": "NVIDIA CORP", "cik": 1045810},
    ]
    assert await c.tickers(limit=1) == rows[:1]
    assert len(calls) == 1
    assert c.default_headers["User-Agent"].startswith("needle/")


async def test_sec_companyfacts_extracts_us_gaap(monkeypatch):
    c = SecClient()
    fake, _ = _canned([{"facts": {"us-gaap": {"Assets": {}}}}, {"facts": {}}])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.companyfacts(320193) == {"Assets": {}}
    assert await c.companyfacts(1) is None


async def test_wikidata_entity_caches(monkeypatch):
    c = WikidataClient()
    payload = {"entities": {"Q1": {"claims": {"P571": []}}}}
    fake, calls = _canned([payload])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.entity("Q1") == {"P571": []}
    assert await c.entity("Q1") == {"P571": []}
    assert len(calls) == 1


def _infobox(cell, label="Key people"):
    return (
        '<table class="infobox vcard"><tbody>'
        '<tr><th scope="row" class="infobox-label">Founder</th>'
        '<td class="infobox-data">Old Founder (CEO)</td></tr>'
        '<tr><th scope="row" class="infobox-label"><div style="display: inline-block;">'
        f'{label}</div></th><td class="infobox-data agent">{cell}</td></tr>'
        '<tr><th scope="row" class="infobox-label">Products</th>'
        '<td class="infobox-data">Cards (chief executive plan)</td></tr></tbody></table>'
    )


def test_infobox_ceos_reads_name_and_role():
    mufg = (
        '<style data-mw-deduplicate="TemplateStyles:r1">.plainlist ol{margin:0}</style>'
        '<div class="plainlist"><ul><li><a href="/wiki/K">Hironori Kamezawa</a> (chairman)</li>'
        "<li>Jun'ichi Hanzawa (president and Group&#160;CEO)"
        '<sup class="reference"><a href="#n">&#91;2&#93;</a></sup></li></ul></div>'
    )
    assert infobox_ceos(_infobox(mufg)) == ["Jun'ichi Hanzawa"]
    hsbc = (
        'Brendan Nelson<br />(<a href="/wiki/C">Group Chairman</a>)<br />'
        "Georges Elhedery<br />(Group Chief Executive)"
    )
    assert infobox_ceos(_infobox(hsbc, label="Key&#160;people")) == ["Georges Elhedery"]
    assert infobox_ceos(_infobox("Ted Sarandos (co-CEO)<br>Greg Peters (co-CEO)")) == [
        "Ted Sarandos",
        "Greg Peters",
    ]


@pytest.mark.parametrize(
    ("cell", "ceos"),
    [
        ("Ann Old (former CEO)<br>Bo Two (deputy CEO)", []),
        ("Akio Toyoda (chairman)", []),
        ("Lei Jun (雷军) (CEO)", ["Lei Jun"]),
        ("Johannes Huber (Chief Executive Officer (CEO))", ["Johannes Huber"]),
        ("<ul><li>Ann Old, chairman</li><li>Bob New (CEO)</li></ul>", ["Bob New"]),
        ("Gary Shiffman, chairman<br>Charles D. Young, CEO", ["Charles D. Young"]),
        ("Ann Old, chairman, Bob New, CEO", []),
        ("Eric Singer (CEO, 2023–)<br>Jared Smith (CEO, 2020–2021)", ["Eric Singer"]),
        (
            "Stephen J. Hemsley (chairman & CEO)<br>Tim Noel (CEO of UnitedHealthcare)",
            ["Stephen J. Hemsley"],
        ),
        ("Bo Two (chief executive officer of a unit)", []),
        ("Ahmet Bolat (deputy chairman & CEO)", ["Ahmet Bolat"]),
        ("Clay Magouyrk and Mike Sicilia (co-CEOs)", ["Clay Magouyrk", "Mike Sicilia"]),
        ("Hessam Nadji (President) &amp; (CEO)", ["Hessam Nadji"]),
        ("Chairman: Ann Old, CEO: Bob New", []),
        ("Bob Heil (CEO Emeritus, Founder)<br>Ash Levitt (CEO, President)", ["Ash Levitt"]),
        ("Bo Two (chairman emeritus and CEO)", ["Bo Two"]),
        ("Jane Roe (CEO, emeritus chair)", ["Jane Roe"]),
        ("Kwak, Noh-jung (CEO)", ["Kwak, Noh-jung"]),
    ],
)
def test_infobox_ceos_binds_the_role_to_the_person(cell, ceos):
    assert infobox_ceos(_infobox(cell)) == ceos


def test_infobox_ceos_reads_only_the_first_key_people_row():
    other_company = _infobox("Bob New (CEO)")
    assert infobox_ceos(_infobox("Akio Toyoda (chairman)") + other_company) == []
    assert infobox_ceos("<p>Key people (CEO)</p>") == []


async def test_wikipedia_ceos_uses_the_enwiki_sitelink(monkeypatch):
    c = WikidataClient()
    fake, calls = _canned(
        [
            {"entities": {"Q1": {"claims": {}, "sitelinks": {"enwiki": {"title": "MUFG"}}}}},
            {"entities": {"Q2": {"claims": {}}}},
            {"parse": {"text": _infobox("Junichi Hanzawa (CEO)")}},
        ]
    )
    monkeypatch.setattr(c, "_request_json", fake)
    await c.entity("Q1")
    await c.entity("Q2")
    assert await c.wikipedia_ceos("Q2") == []
    assert await c.wikipedia_ceos("Q1") == ["Junichi Hanzawa"]
    assert len(calls) == 3
    assert "redirects" not in calls[-1][2]["params"]


async def test_wikidata_resolve_gates_on_company_signals(monkeypatch):
    c = WikidataClient()

    async def fake_get(url, params=None, headers=None):
        return {"search": [{"id": "Q_HUMAN"}, {"id": "Q_CO"}]}

    entities = {
        "Q_HUMAN": {"P31": [_stmt({"id": "Q5"})]},
        "Q_CO": {"P31": [_stmt({"id": "Q783794"})]},
    }

    async def fake_entity(qid):
        return entities[qid]

    monkeypatch.setattr(c, "_get", fake_get)
    monkeypatch.setattr(c, "entity", fake_entity)
    assert await c.resolve("acme") == "Q_CO"


async def test_wikidata_resolve_accepts_lei_signal(monkeypatch):
    c = WikidataClient()

    async def fake_get(url, params=None, headers=None):
        return {"search": [{"id": "Q_X"}]}

    async def fake_entity(qid):
        return {"P1278": [_stmt("LEI123")]}

    monkeypatch.setattr(c, "_get", fake_get)
    monkeypatch.setattr(c, "entity", fake_entity)
    assert await c.resolve("acme") == "Q_X"


async def test_wikidata_country_falls_back_to_hq_location(monkeypatch):
    c = WikidataClient()

    async def fake_entity(qid):
        assert qid == "Q_SC"
        return {"P17": [_stmt({"id": "Q30"})]}

    monkeypatch.setattr(c, "entity", fake_entity)
    assert await c.country_qid({"P17": [_stmt({"id": "Q30"})]}) == "Q30"
    assert await c.country_qid({"P159": [_stmt({"id": "Q_SC"})]}) == "Q30"
    assert await c.country_qid({}) is None


async def test_wikidata_labels_and_aliases(monkeypatch):
    c = WikidataClient()
    payload = {
        "entities": {
            "Q2": {
                "labels": {"en": {"value": "Tim Cook"}},
                "aliases": {"en": [{"value": "Timothy Donald Cook"}]},
            },
            "Q3": {"labels": {}},
        }
    }
    fake, _ = _canned([payload])
    monkeypatch.setattr(c, "_request_json", fake)
    out = await c.labels_and_aliases(["Q2", "Q3", "Q2", ""])
    assert out == {"Q2": ("Tim Cook", ["Timothy Donald Cook"])}


async def test_gleif_exact_name_match_only(monkeypatch):
    c = GleifClient()
    payload = {
        "data": [
            {
                "id": "X1",
                "attributes": {
                    "lei": "LEI_OTHER",
                    "entity": {"legalName": {"name": "Apple Bank"}},
                },
            },
            {
                "id": "X2",
                "attributes": {
                    "lei": "LEI_APPLE",
                    "entity": {"legalName": {"name": "Apple Inc."}},
                },
            },
        ]
    }
    fake, _ = _canned([payload, dict(payload)])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("apple inc.") == "LEI_APPLE"
    assert await c.lei_by_name("Apple") is None
