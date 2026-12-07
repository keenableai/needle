import json

import pytest

from needle.scholar.cli import _gold_paper, _matchable_rows
from needle.shared.cli import has_gold_ids, load_gold_rows


def _load_gold_rows(path):
    return load_gold_rows(path, bench="scholar", gold_ok=has_gold_ids)


def _row(**over):
    r = {
        "query_text": "q",
        "query_origin": json.dumps({"bucket": "title", "suite": "arxiv"}),
        "gold": json.dumps(
            {"ids": {"arxiv": "2606.1"}, "paper_key": "2606.1", "age_bucket": "7d", "domain": "cs"}
        ),
    }
    r.update(over)
    return r


def _write(tmp_path, rows):
    p = tmp_path / "gold.jsonl"
    p.write_text("\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows) + "\n")
    return str(p)


def test_load_gold_rows_valid(tmp_path):
    rows = _load_gold_rows(_write(tmp_path, [_row()]))
    assert len(rows) == 1
    assert rows[0]["gold"]["ids"] == {"arxiv": "2606.1"}
    assert rows[0]["query_origin"]["bucket"] == "title"
    gp = _gold_paper(rows[0])
    assert gp.ids == {"arxiv": "2606.1"}
    assert gp.bucket == "title"


def test_load_gold_rows_skips_malformed(tmp_path):
    rows = _load_gold_rows(
        _write(
            tmp_path,
            [
                _row(),
                "{not valid json",
                _row(gold="{bad json"),
                _row(gold=json.dumps({"ids": {}})),
                _row(gold=json.dumps({"ids": ["x"]})),
                _row(gold=json.dumps({"paper_key": "x"})),
            ],
        )
    )
    assert len(rows) == 1


def test_load_gold_rows_coerces_non_dict_origin(tmp_path):
    rows = _load_gold_rows(_write(tmp_path, [_row(query_origin=json.dumps(["not", "a", "dict"]))]))
    assert len(rows) == 1
    assert rows[0]["query_origin"] == {}
    assert _gold_paper(rows[0]).bucket == "unknown"


def test_load_gold_rows_accepts_nested_objects(tmp_path):
    row = {
        "query_text": "q",
        "query_origin": {"bucket": "body", "suite": "europepmc"},
        "gold": {"ids": {"pmid": "999"}, "paper_key": "999"},
    }
    rows = _load_gold_rows(_write(tmp_path, [row]))
    assert len(rows) == 1
    assert _gold_paper(rows[0]).ids == {"pmid": "999"}


def test_gold_paper_takes_the_title_from_provenance(tmp_path):
    origin = {
        "bucket": "body",
        "suite": "arxiv",
        "provenance": {"title": "Praxis-1: From Video Pretraining to Robot Control"},
    }
    rows = _load_gold_rows(_write(tmp_path, [_row(query_origin=json.dumps(origin))]))
    assert _gold_paper(rows[0]).ids == {
        "arxiv": "2606.1",
        "title": "praxis 1 from video pretraining to robot control",
    }


def test_gold_paper_scores_by_its_ids_when_provenance_is_not_an_object(tmp_path):
    row = {
        "query_text": "q",
        "query_origin": {"bucket": "body", "provenance": "legacy import"},
        "gold": {"ids": {"pmid": "999"}, "paper_key": "999"},
    }
    rows = _load_gold_rows(_write(tmp_path, [row]))
    assert _gold_paper(rows[0]).ids == {"pmid": "999"}
    row["query_origin"]["provenance"] = {"title": ["not", "a", "string"]}
    rows = _load_gold_rows(_write(tmp_path, [row]))
    assert _gold_paper(rows[0]).ids == {"pmid": "999"}


def test_gold_paper_takes_no_title_generate_would_reject(tmp_path):
    for title in ("State-of-the-Art Methods", "A study of the methods"):
        origin = {"bucket": "body", "provenance": {"title": title}}
        rows = _load_gold_rows(_write(tmp_path, [_row(query_origin=json.dumps(origin))]))
        assert _gold_paper(rows[0]).ids == {"arxiv": "2606.1"}, title


def test_gold_paper_takes_a_title_only_from_provenance(tmp_path):
    row = {
        "query_text": "q",
        "query_origin": {"bucket": "body"},
        "gold": {"ids": {"pmid": "999", "title": "methods"}, "paper_key": "999"},
    }
    rows = _load_gold_rows(_write(tmp_path, [row]))
    assert _gold_paper(rows[0]).ids == {"pmid": "999"}


def test_a_row_whose_only_id_is_a_supplied_title_is_skipped_and_reported(tmp_path, capsys):
    title_only = {
        "query_text": "q2",
        "query_origin": {"bucket": "body"},
        "gold": {"ids": {"title": "methods"}, "paper_key": "x"},
    }
    rows = _load_gold_rows(_write(tmp_path, [_row(), title_only]))
    assert len(rows) == 2
    kept = _matchable_rows(rows)
    assert [r["query_text"] for r in kept] == ["q"]
    assert "skipped 1 gold rows with no matchable id" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _matchable_rows(_load_gold_rows(_write(tmp_path, [title_only])))
