import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "redact_names", Path(__file__).parents[1] / "scripts" / "redact_names.py"
)
assert SPEC and SPEC.loader
redact_names = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(redact_names)
redact = redact_names.redact
JANE = redact_names.Person("Jane Roe | Roe v. Acme")
JOSE = redact_names.Person("José Núñez")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Jane Roe v. Acme Corp (2026)", "J R v. Acme Corp (2026)"),
        ("JANE ROE sued. Roe lost.", "J R sued. R lost."),
        ("Roe, Jane", "R, J"),
        ("https://x.test/op/1/jane-roe-v-acme/", "https://x.test/op/1/j-r-v-acme/"),
        ("https://x.test/jane_roe_v._acme.pdf", "https://x.test/j_r_v._acme.pdf"),
        ("https://x.test/?q=jane%20roe", "https://x.test/?q=j%20r"),
        ("https://x.test/roevacme", "https://x.test/rvacme"),
        ("Roe v Acme, No. 1", "R v Acme, No. 1"),
        ("Roe v. Wade", "Roe v. Wade"),
        ("Jane Roebuck", "Jane Roebuck"),
        ("Mary Jane Monroe", "Mary Jane Monroe"),
    ],
)
def test_text_forms(text, expected):
    assert redact(text, [JANE]) == expected


def test_result_that_names_a_person_loses_its_snippet():
    named = {"title": "Roe loses appeal", "url": "u1", "snippet": "a\nJane Roe\nb", "rating": 2}
    other = {"title": "Roe v. Wade", "url": "u2", "snippet": "abortion", "rating": 0}
    assert redact([named, other], [JANE]) == [
        {"title": "R loses appeal", "url": "u1", "snippet": "[redacted]", "rating": 2},
        other,
    ]


def test_every_listed_person_is_redacted():
    row = {"title": "Jane Roe and José Núñez", "snippet": None}
    assert redact(row, [JANE, JOSE]) == {"title": "J R and J N", "snippet": "[redacted]"}


def test_serialized_fields_are_redacted_inside():
    gold = json.dumps({"case_name": "José Núñez v. Acme", "note": "x\nJosé Núñez"}, sort_keys=True)
    assert json.loads(redact(gold, [JOSE])) == {"case_name": "J N v. Acme", "note": "x\nJ N"}


def test_main_redacts_reports_and_query_files(tmp_path, monkeypatch):
    report = tmp_path / "legal.json"
    queries = tmp_path / "legal.jsonl"
    clean = tmp_path / "gold.jsonl"
    report.write_text(json.dumps({"engines": {"e": {"per_query": [{"query": "jane roe acme"}]}}}))
    queries.write_text('{"query_text": "jane roe acme"}\n{"query_text": "núñez"}\n')
    clean.write_text('{"query_text":"other"}\n')
    monkeypatch.setenv("REDACT_NAMES", "Jane Roe | Roe v. Acme\n\nJosé Núñez |\n")
    redact_names.main([str(report), str(queries), str(clean)])
    assert json.loads(report.read_text())["engines"]["e"]["per_query"] == [{"query": "j r acme"}]
    assert queries.read_text() == '{"query_text": "j r acme"}\n{"query_text": "núñez"}\n'
    assert clean.read_text() == '{"query_text":"other"}\n'


def test_main_without_names_changes_nothing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "legal.jsonl"
    path.write_text('{"query_text": "jane roe"}\n')
    monkeypatch.delenv("REDACT_NAMES", raising=False)
    redact_names.main([str(path)])
    assert path.read_text() == '{"query_text": "jane roe"}\n'
    assert "REDACT_NAMES is empty" in capsys.readouterr().out
