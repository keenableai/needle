import json
from datetime import UTC, datetime
from unicodedata import normalize

import pytest

from needle.agentic_rare.cli import query_row
from needle.shared.io import serialize_row
from needle.shared.redact import drop_listed, redact_results

NAMES = """Jane Roe | Roe v. Acme | Mary Smith

José Núñez
Ann Smith-Jones |
"""


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setenv("REDACT_NAMES", NAMES)


def _result(**fields):
    return {"title": "Appeal", "url": "https://x.test/a", "snippet": "text", "rating": 3, **fields}


def _redact(result):
    report = {"k": 5, "engines": {"e": {"mean": 1.0, "per_query": [{"results": [result]}]}}}
    redacted = redact_results(report)
    assert redacted["k"] == 5 and redacted["engines"]["e"]["mean"] == 1.0
    return redacted["engines"]["e"]["per_query"][0]["results"][0]


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "JANE ROE v. ACME CORP (2026)"},
        {"title": "Roe v Acme, No. 1"},
        {"title": "Interview with Mary Smith"},
        {"title": "Roe, Jane"},
        {"title": "Smith-Jones, Ann"},
        {"snippet": "a\nJane\nRoe\nb"},
        {"snippet": normalize("NFD", "by José Núñez")},
        {"reasoning": "The page is about Jane Roe."},
        {"url": "https://x.test/op/1/jane-roe-v-acme/"},
        {"url": "https://x.test/jane_roe_v._acme.pdf"},
        {"url": "https://janeroe.com/"},
        {"url": "https://x.test/roevacme"},
        {"url": "https://x.test/Jos%C3%A9%20N%C3%BA%C3%B1ez"},
    ],
)
def test_result_with_a_listed_form_is_blanked(fields):
    expected = {"title": "[redacted]", "url": "", "snippet": "", "rating": 3}
    if "reasoning" in fields:
        expected["reasoning"] = None
    assert _redact(_result(**fields)) == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "Roe v. Wade"},
        {"title": "Jane Roebuck"},
        {"title": "Mary Jane Monroe"},
        {"title": "Being Mary Jane", "snippet": "Roe v. Wade"},
        {"snippet": None},
    ],
)
def test_other_results_are_unchanged(fields):
    assert _redact(_result(**fields)) == _result(**fields)


def test_drop_listed_looks_inside_serialized_fields():
    gold = {"case_name": "José Núñez v. Acme", "party_tokens": ["josé", "núñez", "acme"]}
    named = serialize_row({"query_text": "nunez appeal", "query_origin": {}, "gold": gold})
    other = serialize_row({"query_text": "roe v wade", "query_origin": {}, "gold": {}})
    assert drop_listed([named, other]) == [other]


def test_drop_listed_looks_at_metadata_keys():
    hour = datetime(2026, 7, 1, tzinfo=UTC)
    named = query_row({"query_text": "q", "metadata": {"Jane Roe": "speaker"}}, hour_ts=hour)
    assert drop_listed([named]) == []


@pytest.mark.parametrize("value", ["", " \n|\n"])
def test_empty_list_changes_nothing(monkeypatch, value):
    monkeypatch.setenv("REDACT_NAMES", value)
    rows = [{"query_text": "Jane Roe", "gold": json.dumps({})}]
    assert drop_listed(rows) == rows
    assert _redact(_result(title="Jane Roe")) == _result(title="Jane Roe")
