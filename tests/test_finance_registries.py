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


async def test_gleif_exact_name_match_only_and_active_issued(monkeypatch):
    c = GleifClient()
    payload = {
        "data": [
            {
                "id": "X0",
                "attributes": {
                    "lei": "LEI_LAPSED",
                    "entity": {"legalName": {"name": "Apple Inc."}, "status": "ACTIVE"},
                    "registration": {"status": "LAPSED"},
                },
            },
            {
                "id": "X1",
                "attributes": {
                    "lei": "LEI_OTHER",
                    "entity": {"legalName": {"name": "Apple Bank"}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
            {
                "id": "X2",
                "attributes": {
                    "lei": "LEI_APPLE",
                    "entity": {"legalName": {"name": "Apple Inc."}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
        ]
    }
    fake, _ = _canned([payload, dict(payload)])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("apple inc.") == "LEI_APPLE"
    assert await c.lei_by_name("Apple") is None


async def test_gleif_lei_by_name_rejects_ambiguous_or_truncated_matches(monkeypatch):
    c = GleifClient()
    assert c.min_interval_s >= 1.0
    ambiguous = {
        "meta": {"pagination": {"lastPage": 1}},
        "data": [
            {
                "id": "LEI_NJ",
                "attributes": {
                    "lei": "LEI_NJ",
                    "entity": {"legalName": {"name": "First Bank"}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
            {
                "id": "LEI_NC",
                "attributes": {
                    "lei": "LEI_NC",
                    "entity": {"legalName": {"name": "First Bank"}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
        ],
    }
    truncated = {
        "meta": {"pagination": {"lastPage": 2}},
        "data": [
            {
                "id": "LEI_ONLY_ON_PAGE1",
                "attributes": {
                    "lei": "LEI_ONLY_ON_PAGE1",
                    "entity": {"legalName": {"name": "First Bank"}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
            {
                "id": "LEI_HOLDINGS",
                "attributes": {
                    "lei": "LEI_HOLDINGS",
                    "entity": {"legalName": {"name": "First Bank Holdings"}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
        ],
    }
    fake, _ = _canned([ambiguous, truncated])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("First Bank") is None
    assert await c.lei_by_name("First Bank") is None


async def test_gleif_lei_is_current_rejects_lapsed_and_renamed(monkeypatch):
    c = GleifClient()
    lapsed = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "Marvell Technology Group Ltd."},
                    "status": "ACTIVE",
                },
                "registration": {"status": "LAPSED"},
            }
        }
    }
    renamed = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "BlackRock Finance, Inc."},
                    "status": "ACTIVE",
                    "otherNames": [{"name": "BLACKROCK, INC.", "type": "PREVIOUS_LEGAL_NAME"}],
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    renamed_abbrev = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "ORACLE SYSTEMS CORPORATION"},
                    "status": "ACTIVE",
                    "otherNames": [{"name": "Oracle Corporation", "type": "PREVIOUS_LEGAL_NAME"}],
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    current = {
        "data": {
            "attributes": {
                "entity": {"legalName": {"name": "NVIDIA CORPORATION"}, "status": "ACTIVE"},
                "registration": {"status": "ISSUED"},
            }
        }
    }
    current_amp = {
        "data": {
            "attributes": {
                "entity": {"legalName": {"name": "ELI LILLY AND COMPANY"}, "status": "ACTIVE"},
                "registration": {"status": "ISSUED"},
            }
        }
    }
    unrelated = {
        "data": {
            "attributes": {
                "entity": {"legalName": {"name": "Nordic Credit Rating AS"}, "status": "ACTIVE"},
                "registration": {"status": "ISSUED"},
            }
        }
    }
    fake, _ = _canned([lapsed, renamed, renamed_abbrev, current, current_amp, unrelated])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_is_current("8DF36O58U3QIHUCGZB18", "MARVELL TECHNOLOGY, INC.") is False
    assert await c.lei_is_current("549300LRIF3NWCU26A80", "BlackRock, Inc.") is False
    assert await c.lei_is_current("549300FL0LHI0TEZ8V48", "ORACLE CORP") is False
    assert await c.lei_is_current("549300S4KLFTLO7GSQ80", "NVIDIA Corp") is True
    assert await c.lei_is_current("FRDRIPF3EKNDJ2CQJL29", "ELI LILLY & Co") is True
    assert await c.lei_is_current("549300MLUDYVRQOOXS22", "Apple Inc.") is False


async def test_gleif_lei_is_current_distinguishes_404_from_transport_error(monkeypatch):
    c = GleifClient()
    responses = iter(
        [
            (None, {"error_type": "http_error", "error_message": "404: Not Found"}),
            (None, {"error_type": "timeout", "error_message": "timed out"}),
        ]
    )

    async def fake_request_json(method, url, **kwargs):
        return next(responses)

    monkeypatch.setattr(c, "_request_json", fake_request_json)
    assert await c.lei_is_current("00000000000000000000", "Fake Corp") is False
    assert await c.lei_is_current("549300S4KLFTLO7GSQ80", "NVIDIA Corp") is None


async def test_gleif_lei_by_name_strips_commas_in_filter_and_matches_punctuated_name(monkeypatch):
    c = GleifClient()
    payload = {
        "meta": {"pagination": {"lastPage": 1}},
        "data": [
            {
                "id": "549300LRIF3NWCU26A80",
                "attributes": {
                    "lei": "549300LRIF3NWCU26A80",
                    "entity": {
                        "legalName": {"name": "BlackRock Finance, Inc."},
                        "status": "ACTIVE",
                    },
                    "registration": {"status": "ISSUED"},
                },
            },
            {
                "id": "5493006R3N5X12345678",
                "attributes": {
                    "lei": "5493006R3N5X12345678",
                    "entity": {"legalName": {"name": "BlackRock, Inc."}, "status": "ACTIVE"},
                    "registration": {"status": "ISSUED"},
                },
            },
        ],
    }
    fake, calls = _canned([payload])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("BlackRock, Inc.") == "5493006R3N5X12345678"
    assert len(calls) == 1
    assert calls[0][2]["params"]["filter[entity.names]"] == "BlackRock Inc.,blackrock incorporated"
    assert calls[0][2]["params"]["page[size]"] == 100


async def test_gleif_lei_is_current_distinguishes_parent_and_subsidiary(monkeypatch):
    c = GleifClient()
    parent = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "THE GOLDMAN SACHS GROUP, INC."},
                    "status": "ACTIVE",
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    subsidiary = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "GOLDMAN SACHS & CO. LLC"},
                    "status": "ACTIVE",
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    holdings_parent = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "Acme Holdings Inc."},
                    "status": "ACTIVE",
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    dotted_llc = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "Acme Limited Liability Company"},
                    "status": "ACTIVE",
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    fake, _ = _canned([parent, subsidiary, holdings_parent, dotted_llc])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_is_current("784F5XWPLTWKTBV3E584", "GOLDMAN SACHS GROUP INC") is True
    assert await c.lei_is_current("FOR8UP27PHTHYVLBNG30", "GOLDMAN SACHS GROUP INC") is False
    assert await c.lei_is_current("00000000000000000001", "Acme Inc.") is False
    assert await c.lei_is_current("00000000000000000002", "Acme L.L.C.") is True


async def test_gleif_lei_is_current_accepts_alt_language_and_translit_but_not_trading_name(
    monkeypatch,
):
    c = GleifClient()
    sony_alt_lang = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "ソニーグループ株式会社"},
                    "status": "ACTIVE",
                    "otherNames": [
                        {
                            "name": "Sony Group Corporation",
                            "type": "ALTERNATIVE_LANGUAGE_LEGAL_NAME",
                        }
                    ],
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    translit_rec = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "АКЦИОНЕРНОЕ ОБЩЕСТВО"},
                    "status": "ACTIVE",
                    "transliteratedOtherNames": [
                        {
                            "name": "Example Holdings Corporation",
                            "type": "PREFERRED_ASCII_TRANSLITERATED_LEGAL_NAME",
                        }
                    ],
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    trading_only = {
        "data": {
            "attributes": {
                "entity": {
                    "legalName": {"name": "Toyota Motor Europe NV/SA"},
                    "status": "ACTIVE",
                    "otherNames": [
                        {
                            "name": "Toyota Motor Corporation",
                            "type": "TRADING_OR_OPERATING_NAME",
                        }
                    ],
                },
                "registration": {"status": "ISSUED"},
            }
        }
    }
    fake, _ = _canned([sony_alt_lang, translit_rec, trading_only])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_is_current("529900R5WX9N2OI2N910", "Sony Group Corp") is True
    assert await c.lei_is_current("00000000000000000003", "Example Holdings Corp") is True
    assert await c.lei_is_current("21380076YXF6KFRJMP45", "Toyota Motor Corp") is False


def _gleif_record(name, *, lei_code="", status="ACTIVE", registration="ISSUED"):
    return {
        "attributes": {
            "lei": lei_code,
            "entity": {"legalName": {"name": name}, "status": status},
            "registration": {"status": registration},
        }
    }


async def test_gleif_lei_is_current_accepts_late_renewal_but_not_closed_records(monkeypatch):
    c = GleifClient()
    name = "NORTHROP GRUMMAN CORPORATION"
    records = [
        _gleif_record(name, registration="LAPSED"),
        _gleif_record(name, registration="PENDING_TRANSFER"),
        _gleif_record(name, registration="PENDING_ARCHIVAL"),
        _gleif_record(name, registration="RETIRED"),
        _gleif_record(name, registration="DUPLICATE"),
        _gleif_record(name, status="INACTIVE", registration="LAPSED"),
    ]
    fake, _ = _canned([{"data": record} for record in records])
    monkeypatch.setattr(c, "_request_json", fake)
    results = [
        await c.lei_is_current("RIMU48P07456QXSO0R61", "NORTHROP GRUMMAN CORP") for _ in records
    ]
    assert results == [True, True, True, False, False, False]


async def test_gleif_lei_is_current_ignores_apostrophes(monkeypatch):
    c = GleifClient()
    cases = [
        ("O'Reilly Automotive, Inc.", "O REILLY AUTOMOTIVE INC"),
        ("O\u2019Reilly Automotive, Inc.", "OREILLY AUTOMOTIVE INC"),
        ("MCDONALD'S CORPORATION", "MCDONALDS CORP"),
    ]
    fake, _ = _canned([{"data": _gleif_record(gleif_name)} for gleif_name, _ in cases])
    monkeypatch.setattr(c, "_request_json", fake)
    for _, sec_title in cases:
        assert await c.lei_is_current("549300K2RLMQL149Q332", sec_title) is True


async def test_gleif_lei_by_name_finds_the_full_legal_form_of_an_abbreviated_title(monkeypatch):
    c = GleifClient()
    payload = {
        "data": [
            _gleif_record("ORACLE CORPORATION", lei_code="1Z4GXXU7ZHVWFCD8TV52"),
            _gleif_record("Oracle Corporation UK Limited", lei_code="254900H5XMH7XWWGM795"),
        ]
    }
    fake, calls = _canned([payload])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("ORACLE CORP") == "1Z4GXXU7ZHVWFCD8TV52"
    assert calls[0][2]["params"]["filter[entity.names]"] == "ORACLE CORP,oracle corporation"


async def test_gleif_lei_is_current_keeps_word_boundaries_but_joins_initials(monkeypatch):
    c = GleifClient()
    cases = [
        ("FirstBank", "First Bank", False),
        ("Heineken Holding N.V.", "HEINEKEN HOLDING N V", True),
        ("C.H. Robinson Worldwide, Inc.", "C. H. ROBINSON WORLDWIDE, INC.", True),
        ("U.S. BANCORP", "US BANCORP", True),
    ]
    fake, _ = _canned([{"data": _gleif_record(gleif_name)} for gleif_name, _, _ in cases])
    monkeypatch.setattr(c, "_request_json", fake)
    for _, sec_title, expected in cases:
        assert await c.lei_is_current("549300OBO7DOF2KOP535", sec_title) is expected


async def test_gleif_lei_by_name_matches_an_alternative_language_legal_name(monkeypatch):
    c = GleifClient()
    sony = _gleif_record("ソニーグループ株式会社", lei_code="529900R5WX9N2OI2N910")
    sony["attributes"]["entity"]["otherNames"] = [
        {"name": "Sony Group Corporation", "type": "ALTERNATIVE_LANGUAGE_LEGAL_NAME"}
    ]
    fake, calls = _canned([{"data": [sony]}])
    monkeypatch.setattr(c, "_request_json", fake)
    assert await c.lei_by_name("Sony Group Corp") == "529900R5WX9N2OI2N910"
    assert calls[0][2]["params"]["filter[entity.names]"] == "Sony Group Corp,sony group corporation"
