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


async def test_phrase_filings_reads_accessions_and_dates(monkeypatch):
    client = EdgarClient()
    seen = {}

    async def fake_get(url, params=None, headers=None):
        seen.update(params)
        return {
            "hits": {
                "hits": [
                    {"_source": {"adsh": "0001650372-26-000024", "file_date": "2026-04-30"}},
                    {"_source": {"adsh": "0001650372-26-000024", "file_date": "2026-04-30"}},
                    {"_source": {"adsh": "0001650372-26-000027", "file_date": "2026-05-01"}},
                    {"_source": {}},
                ]
            }
        }

    monkeypatch.setattr(client, "_get", fake_get)
    hits = await client.phrase_filings("quarter ended March 31, 2026", 1650372)
    assert hits == [
        ("0001650372-26-000024", "2026-04-30"),
        ("0001650372-26-000027", "2026-05-01"),
    ]
    assert seen == {"q": '"quarter ended March 31, 2026"', "ciks": "0001650372"}


async def test_phrase_filings_empty_on_error(monkeypatch):
    client = EdgarClient()

    async def fake_get(url, params=None, headers=None):
        return None

    monkeypatch.setattr(client, "_get", fake_get)
    assert await client.phrase_filings("x y", 1) == []
