from needle.finance.sources import EdgarClient, html_text, quarterly_facts


def _fact(val, start, end, fy, fp, form="10-Q"):
    return {"val": val, "start": start, "end": end, "fy": fy, "fp": fp, "form": form}


FACTS = {
    "NetIncomeLoss": {
        "units": {
            "USD": [
                _fact(100, "2026-01-01", "2026-03-31", 2026, "Q1"),
                _fact(90, "2025-10-01", "2025-12-31", 2026, "Q1", form="10-K"),
                _fact(80, "2025-07-01", "2025-09-30", 2025, "Q3"),
                _fact(999, "2025-01-01", "2025-09-30", 2025, "Q3"),
                _fact(70, "2025-04-01", "2025-06-30", 2025, "Q2"),
                _fact(None, "2025-01-01", "2025-03-31", 2025, "Q1"),
            ]
        }
    }
}


def test_quarterly_facts_filters_and_orders():
    facts = quarterly_facts(FACTS, "net_income")
    assert [(f.fy, f.fp, f.value) for f in facts] == [
        (2026, "Q1", 100.0),
        (2025, "Q3", 80.0),
        (2025, "Q2", 70.0),
    ]


def test_quarterly_facts_rejects_ytd_spans():
    values = [f.value for f in quarterly_facts(FACTS, "net_income")]
    assert 999.0 not in values


def test_quarterly_facts_eps_uses_per_share_unit():
    facts = {
        "EarningsPerShareDiluted": {
            "units": {"USD/shares": [_fact(1.05, "2026-01-01", "2026-03-31", 2026, "Q1")]}
        }
    }
    out = quarterly_facts(facts, "eps_diluted")
    assert [(f.fp, f.value) for f in out] == [("Q1", 1.05)]


def test_quarterly_facts_drops_mislabeled_fy_collisions_and_year_gaps():
    facts = {
        "EarningsPerShareDiluted": {
            "units": {
                "USD/shares": [
                    # Prior-year comparative row in the 2024 Q1 10-Q (ignored via filed lag)
                    {
                        **_fact(8.47, "2023-01-01", "2023-03-31", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001037646-24-000012",
                    },
                    # True 2024 Q1 current period
                    {
                        **_fact(8.24, "2024-01-01", "2024-03-31", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001037646-24-000012",
                    },
                    # 2025 Q1 filing that forgot to bump DocumentFiscalYearFocus (still fy=2024)
                    {
                        **_fact(7.81, "2025-01-01", "2025-03-31", 2024, "Q1"),
                        "filed": "2025-05-02",
                        "accn": "0001037646-25-000010",
                    },
                    # Multi-year typo (end in 2026, fy=2024)
                    {
                        **_fact(11.55, "2026-04-01", "2026-06-30", 2024, "Q2"),
                        "filed": "2026-07-31",
                        "accn": "0001037646-26-000020",
                    },
                    # Clean 2026 Q1 filing (with comparative 2025 Q1 in same accession)
                    {
                        **_fact(7.81, "2025-01-01", "2025-03-31", 2026, "Q1"),
                        "filed": "2026-05-08",
                        "accn": "0001037646-26-000011",
                    },
                    {
                        **_fact(8.33, "2026-01-01", "2026-03-31", 2026, "Q1"),
                        "filed": "2026-05-08",
                        "accn": "0001037646-26-000011",
                    },
                ]
            }
        }
    }
    out = quarterly_facts(facts, "eps_diluted")
    assert [(f.fy, f.fp, f.value, f.end) for f in out] == [(2026, "Q1", 8.33, "2026-03-31")]


def test_quarterly_facts_drops_chronologically_inverted_fiscal_quarters():
    # NetApp pattern: Q3 FY2026 ends Jan 2026, while Q1 FY2027 (ending Jul 2026) was mis-tagged fy=2026.
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(299_000_000, "2024-10-26", "2025-01-24", 2025, "Q3"),
                        "filed": "2025-03-04",
                        "accn": "0001002047-25-000010",
                    },
                    {
                        **_fact(334_000_000, "2025-10-25", "2026-01-23", 2026, "Q3"),
                        "filed": "2026-03-03",
                        "accn": "0001002047-26-000010",
                    },
                    {
                        **_fact(375_000_000, "2026-04-25", "2026-07-31", 2026, "Q1"),
                        "filed": "2026-09-02",
                        "accn": "0001002047-26-000020",
                    },
                ]
            }
        }
    }
    out = quarterly_facts(facts, "net_income")
    assert [(f.fy, f.fp, f.value, f.end) for f in out] == [
        (2025, "Q3", 299_000_000.0, "2025-01-24")
    ]


def test_quarterly_facts_propagates_conflicts_across_fallback_concepts():
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(100, "2024-01-01", "2024-03-31", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001-24-000001",
                    },
                    {
                        **_fact(120, "2025-01-01", "2025-03-31", 2024, "Q1"),
                        "filed": "2025-05-10",
                        "accn": "0001-25-000001",
                    },
                ]
            }
        },
        "ProfitLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(120, "2025-01-01", "2025-03-31", 2024, "Q1"),
                        "filed": "2025-05-10",
                        "accn": "0001-25-000001",
                    },
                ]
            }
        },
    }
    assert quarterly_facts(facts, "net_income") == []


def test_quarterly_facts_keeps_late_10q_current_period_and_drops_comparative():
    # Late Q1 FY2023 10-Q filed >180 days after quarter end (e.g. Nov 2023 for Mar 2023 quarter).
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(10_000_000, "2022-01-01", "2022-03-31", 2023, "Q1"),
                        "filed": "2023-11-20",
                        "accn": "0001558370-23-019225",
                    },
                    {
                        **_fact(12_000_000, "2023-01-01", "2023-03-31", 2023, "Q1"),
                        "filed": "2023-11-20",
                        "accn": "0001558370-23-019225",
                    },
                ]
            }
        }
    }
    out = quarterly_facts(facts, "net_income")
    assert [(f.fy, f.fp, f.value, f.end) for f in out] == [(2023, "Q1", 12_000_000.0, "2023-03-31")]


def test_quarterly_facts_ignores_subsequent_disclosure_and_comparative_only_stub():
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(50_000_000, "2024-01-01", "2024-03-31", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001-24-000010",
                    },
                    {
                        **_fact(40_000_000, "2022-01-01", "2022-03-31", 2023, "Q1"),
                        "filed": "2023-05-10",
                        "accn": "0001-23-000010",
                    },
                ]
            }
        },
        "CommonStockDividendsPerShareDeclared": {
            "units": {
                "USD/shares": [
                    {
                        **_fact(0.25, "2024-04-01", "2024-06-30", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001-24-000010",
                    }
                ]
            }
        },
    }
    out = quarterly_facts(facts, "net_income")
    assert [(f.fy, f.fp, f.value, f.end) for f in out] == [(2024, "Q1", 50_000_000.0, "2024-03-31")]


def test_quarterly_facts_keeps_quarter_when_an_unrelated_fact_ends_days_later():
    filing = {"filed": "2026-05-01", "accn": "0001193125-26-201058"}
    facts = {
        "NetIncomeLoss": {
            "units": {"USD": [{**_fact(100, "2025-12-29", "2026-03-29", 2026, "Q1"), **filing}]}
        },
        "ImpairmentOfIntangibleAssetsExcludingGoodwill": {
            "units": {"USD": [{**_fact(5, "2026-01-01", "2026-03-31", 2026, "Q1"), **filing}]}
        },
    }
    out = quarterly_facts(facts, "net_income")
    assert [(f.value, f.end) for f in out] == [(100.0, "2026-03-29")]


def test_quarterly_facts_detects_cross_concept_inversion_on_emitted_end():
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(100, "2024-01-01", "2024-03-31", 2024, "Q1"),
                        "filed": "2024-05-10",
                        "accn": "0001-24-000001",
                    },
                    {
                        **_fact(110, "2024-01-01", "2024-03-31", 2024, "Q2"),
                        "filed": "2024-08-10",
                        "accn": "0001-24-000002",
                    },
                ]
            }
        },
        "ProfitLoss": {
            "units": {
                "USD": [
                    {
                        **_fact(130, "2024-04-01", "2024-06-30", 2024, "Q2"),
                        "filed": "2024-08-10",
                        "accn": "0001-24-000003",
                    },
                ]
            }
        },
    }
    assert quarterly_facts(facts, "net_income") == []


def test_quarterly_facts_rejects_a_conflict_that_only_another_field_shows():
    first = {"filed": "2024-05-10", "accn": "0001-24-000001"}
    mislabeled = {"filed": "2025-05-10", "accn": "0001-25-000001"}
    facts = {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    {**_fact(100, "2024-01-01", "2024-03-31", 2024, "Q1"), **first},
                    {**_fact(120, "2025-01-01", "2025-03-31", 2024, "Q1"), **mislabeled},
                ]
            }
        },
        "EarningsPerShareDiluted": {
            "units": {
                "USD/shares": [{**_fact(1.2, "2025-01-01", "2025-03-31", 2024, "Q1"), **mislabeled}]
            }
        },
    }
    assert quarterly_facts(facts, "eps_diluted") == []


def test_html_text_strips_markup():
    html = "<html><head><title>x</title></head><body><p>Net income was <b>$5</b></p><script>bad()</script></body></html>"
    assert html_text(html) == "Net income was $5"


def test_html_text_skips_inline_xbrl_header():
    html = (
        '<body><div style="display:none"><ix:header><ix:hidden>'
        "<ix:nonNumeric>lly:MounjaroMember</ix:nonNumeric></ix:hidden>"
        "<ix:resources>country:US</ix:resources></ix:header></div>"
        "<p>Mounjaro revenue grew</p></body>"
    )
    assert html_text(html) == "Mounjaro revenue grew"


async def test_full_text_filings_reads_accessions_in_the_date_window(monkeypatch):
    client = EdgarClient()
    seen = {}

    async def fake_get(url, params=None, headers=None):
        seen.update(params)
        return {
            "hits": {
                "hits": [
                    {"_source": {"adsh": "0001650372-26-000024"}},
                    {"_source": {"adsh": "0001650372-26-000024"}},
                    {"_source": {"adsh": "0001650372-26-000027"}},
                    {"_source": {}},
                ]
            }
        }

    monkeypatch.setattr(client, "_get", fake_get)
    hits = await client.full_text_filings(
        '"quarter ended March 31, 2026"', 1650372, start="2026-03-16", end="2026-06-14"
    )
    assert hits == {"0001650372-26-000024", "0001650372-26-000027"}
    assert seen == {
        "q": '"quarter ended March 31, 2026"',
        "ciks": "0001650372",
        "dateRange": "custom",
        "startdt": "2026-03-16",
        "enddt": "2026-06-14",
        "from": 0,
    }


async def test_full_text_filings_pages_through_every_hit(monkeypatch):
    client = EdgarClient()
    offsets = []

    async def fake_get(url, params=None, headers=None):
        offsets.append(params["from"])
        first = params["from"] == 0
        adsh = "0000000001-26-000001" if first else "0000000001-26-000009"
        return {
            "hits": {
                "total": {"value": 3},
                "hits": [{"_source": {"adsh": adsh}}] * (2 if first else 1),
            }
        }

    monkeypatch.setattr(client, "_get", fake_get)
    hits = await client.full_text_filings('"x y"', 1, start="2026-01-01", end="2026-02-01")
    assert hits == {"0000000001-26-000001", "0000000001-26-000009"}
    assert offsets == [0, 2]


async def test_full_text_filings_none_when_the_search_fails(monkeypatch):
    client = EdgarClient()
    capped = {
        "hits": {
            "total": {"value": 10_000, "relation": "gte"},
            "hits": [{"_source": {"adsh": "0000000001-26-000001"}}],
        }
    }
    replies = iter([None, {"error": "rate limited"}, capped, {"hits": {"hits": []}}])

    async def fake_get(url, params=None, headers=None):
        return next(replies)

    monkeypatch.setattr(client, "_get", fake_get)
    window = {"start": "2026-01-01", "end": "2026-02-01"}
    assert await client.full_text_filings('"x y"', 1, **window) is None
    assert await client.full_text_filings('"x y"', 1, **window) is None
    assert await client.full_text_filings('"x y"', 1, **window) is None
    assert await client.full_text_filings('"x y"', 1, **window) == set()
