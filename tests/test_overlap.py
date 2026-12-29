from needle.shared.overlap import (
    compact_daily,
    independence_totals,
    overlap_rows,
    uniqueness_rows,
)


def _report(per_query_by_engine):
    return {"engines": {name: {"per_query": pqs} for name, pqs in per_query_by_engine.items()}}


def _pq(urls, error=None):
    return {"search_error": error, "results": [{"url": u} for u in urls]}


def test_overlap_rows_pairs():
    report = _report(
        {
            "e1": [_pq(["https://a.com", "https://b.com"]), _pq(["https://a.com"])],
            "e2": [_pq(["https://a.com", "https://c.com"]), _pq(["https://d.com"])],
            "e3": [_pq(["https://b.com/"]), _pq([])],
        }
    )
    rows = overlap_rows(report, ts="2026-07-02T10:00Z")
    by_pair = {(r["a"], r["b"]): r for r in rows}
    assert set(by_pair) == {("e1", "e2"), ("e1", "e3"), ("e2", "e3")}
    r12 = by_pair[("e1", "e2")]
    assert r12["num_queries"] == 2
    assert r12["shared_urls"] == 1
    assert r12["union_urls"] == 5
    assert r12["ts"] == "2026-07-02T10:00Z"


def test_overlap_skips_errors_and_double_empty():
    report = _report(
        {
            "e1": [_pq(["https://a.com"]), _pq([]), _pq(["https://a.com"])],
            "e2": [_pq([], error={"error_type": "transport"}), _pq([]), _pq(["https://a.com"])],
        }
    )
    (row,) = overlap_rows(report, ts="t")
    assert row["num_queries"] == 1


def test_overlap_url_normalization_joins_variants():
    report = _report(
        {
            "e1": [_pq_labeled([("https://www.a.com/x/", "SM")])],
            "e2": [_pq_labeled([("http://a.com/x", "FailsM")])],
        }
    )
    (row,) = overlap_rows(report, ts="t")
    assert row["low_shared_urls"] == 1
    assert row["num_suspect"] == 1


def test_uniqueness_rows():
    report = _report(
        {
            "e1": [_pq(["https://a.com", "https://b.com"]), _pq(["https://x.com"])],
            "e2": [_pq(["https://www.a.com/"]), _pq(["https://y.com"])],
            "e3": [_pq(["https://c.com"]), _pq([], error={"error_type": "transport"})],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["e1"] == {
        "ts": "t",
        "engine": "e1",
        "unique_urls": 2,
        "total_urls": 3,
        "unique_relevant_urls": 0,
    }
    assert by_engine["e2"] == {
        "ts": "t",
        "engine": "e2",
        "unique_urls": 1,
        "total_urls": 2,
        "unique_relevant_urls": 0,
    }
    assert by_engine["e3"] == {
        "ts": "t",
        "engine": "e3",
        "unique_urls": 1,
        "total_urls": 1,
        "unique_relevant_urls": 0,
    }


def test_uniqueness_skips_queries_with_no_other_engine():
    report = _report(
        {
            "e1": [_pq(["https://a.com"])],
            "e2": [_pq([], error={"error_type": "transport"})],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["e1"] == {
        "ts": "t",
        "engine": "e1",
        "unique_urls": 0,
        "total_urls": 0,
        "unique_relevant_urls": 0,
    }


def test_uniqueness_ignores_same_family_engines():
    report = _report(
        {
            "exa": [_pq(["https://a.com", "https://b.com"])],
            "exa-instant": [_pq(["https://a.com"])],
            "exa-lite": [_pq(["https://a.com"])],
            "google": [_pq(["https://b.com"])],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["exa"]["unique_urls"] == 1
    assert by_engine["exa"]["total_urls"] == 2
    assert by_engine["exa-instant"]["unique_urls"] == 1
    assert by_engine["exa-lite"]["unique_urls"] == 1
    assert by_engine["google"]["unique_urls"] == 0


def test_uniqueness_treats_keenable_modes_as_one_family():
    report = _report(
        {
            "keenable-realtime": [_pq(["https://a.com", "https://b.com"])],
            "keenable-lite": [_pq(["https://a.com"])],
            "google": [_pq(["https://b.com"])],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["keenable-realtime"]["unique_urls"] == 1
    assert by_engine["keenable-lite"]["unique_urls"] == 1
    assert by_engine["google"]["unique_urls"] == 0


def test_uniqueness_treats_octen_and_octen_premier_as_one_family():
    report = _report(
        {
            "octen": [_pq(["https://a.com", "https://b.com"])],
            "octen-premier": [_pq(["https://a.com"])],
            "google": [_pq(["https://b.com"])],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["octen"]["unique_urls"] == 1
    assert by_engine["octen-premier"]["unique_urls"] == 1


def test_uniqueness_skips_queries_with_only_family_engines():
    report = _report(
        {
            "exa": [_pq(["https://a.com"])],
            "exa-instant": [_pq(["https://a.com"])],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["exa"]["total_urls"] == 0
    assert by_engine["exa-instant"]["total_urls"] == 0


def _pq_labeled(url_labels, error=None):
    return {
        "search_error": error,
        "results": [{"url": u, "label": lab} for u, lab in url_labels],
    }


def test_overlap_rows_low_relevance_sharing():
    report = _report(
        {
            "e1": [
                _pq_labeled(
                    [
                        ("https://junk1.com", "SM"),
                        ("https://junk2.com", "FailsM"),
                        ("https://good.com", "FullyM"),
                    ]
                )
            ],
            "e2": [
                _pq_labeled(
                    [
                        ("https://junk1.com", "MM"),
                        ("https://junk2.com", "SM"),
                        ("https://good.com", "HM"),
                    ]
                )
            ],
            "e3": [_pq_labeled([("https://good.com", "FullyM"), ("https://junk1.com", "HM")])],
        }
    )
    rows = overlap_rows(report, ts="t")
    by_pair = {(r["a"], r["b"]): r for r in rows}
    r12 = by_pair[("e1", "e2")]
    assert r12["low_shared_urls"] == 2
    assert r12["num_suspect"] == 1
    r13 = by_pair[("e1", "e3")]
    assert r13["low_shared_urls"] == 0
    assert r13["num_suspect"] == 0


def test_overlap_rows_low_relevance_ignores_unjudged():
    report = _report(
        {
            "e1": [_pq(["https://a.com", "https://b.com"])],
            "e2": [_pq(["https://a.com", "https://b.com"])],
        }
    )
    (row,) = overlap_rows(report, ts="t")
    assert row["low_shared_urls"] == 0
    assert row["num_suspect"] == 0


def test_overlap_rows_suspect_counts_shared3_without_judgements():
    report = _report(
        {
            "e1": [_pq(["https://a.com", "https://b.com", "https://c.com"])],
            "e2": [_pq(["https://a.com", "https://b.com", "https://c.com"])],
        }
    )
    (row,) = overlap_rows(report, ts="t")
    assert row["num_suspect"] == 1
    assert row["low_shared_urls"] == 0


def test_overlap_rows_suspect_counts_single_shared_low_url():
    report = _report(
        {
            "e1": [_pq_labeled([("https://junk.com", "SM"), ("https://good.com", "FullyM")])],
            "e2": [_pq_labeled([("https://junk.com", "FailsM"), ("https://other.com", "HM")])],
        }
    )
    (row,) = overlap_rows(report, ts="t")
    assert row["num_suspect"] == 1
    assert row["low_shared_urls"] == 1


def test_uniqueness_relevant_only_by_label():
    report = _report(
        {
            "e1": [
                _pq_labeled(
                    [
                        ("https://good1.com", "FullyM"),
                        ("https://good2.com", "HM"),
                        ("https://junk.com", "SM"),
                    ]
                )
            ],
            "e2": [_pq_labeled([("https://good1.com", "HM"), ("https://junk.com", "FullyM")])],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["e1"]["unique_relevant_urls"] == 1
    assert by_engine["e2"]["unique_relevant_urls"] == 0


def _pq_hit(urls, hit_rank):
    return dict(_pq(urls), hit_rank=hit_rank)


def test_uniqueness_relevant_only_by_hit_rank():
    report = _report(
        {
            "e1": [_pq_hit(["https://miss.com", "https://gold.com"], 2)],
            "e2": [_pq_hit(["https://gold.com"], 1)],
            "e3": [_pq_hit(["https://other.com"], None)],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["e1"]["unique_relevant_urls"] == 0
    assert by_engine["e2"]["unique_relevant_urls"] == 0
    assert by_engine["e3"]["unique_relevant_urls"] == 0


def test_uniqueness_counts_relevant_url_no_other_family_returned():
    report = _report(
        {
            "e1": [_pq_hit(["https://gold.com"], 1)],
            "e2": [_pq_hit(["https://other.com"], None)],
        }
    )
    by_engine = {r["engine"]: r for r in uniqueness_rows(report, ts="t")}
    assert by_engine["e1"]["unique_relevant_urls"] == 1
    assert by_engine["e2"]["unique_relevant_urls"] == 0


def test_overlap_and_uniqueness_exclude_ultimate():
    report = _report(
        {
            "e1": [_pq(["https://a.com"])],
            "e2": [_pq(["https://b.com"])],
            "ultimate": [_pq(["https://a.com", "https://b.com"])],
        }
    )
    rows = overlap_rows(report, ts="t")
    assert {(r["a"], r["b"]) for r in rows} == {("e1", "e2")}
    urows = uniqueness_rows(report, ts="t")
    assert {r["engine"] for r in urows} == {"e1", "e2"}
    assert all(r["unique_urls"] == 1 for r in urows)


def _pair_row(ts, a, b, n):
    return {
        "ts": ts,
        "a": a,
        "b": b,
        "num_suspect": n,
        "low_shared_urls": n,
        "shared_urls": n,
        "union_urls": 2 * n,
        "num_queries": 10,
    }


def _unique_row(ts):
    return {"ts": ts, "engine": "e1", "unique_urls": 1, "total_urls": 5, "unique_relevant_urls": 1}


def test_independence_totals_sum_pairs_and_engines():
    overlap = [
        _pair_row("2026-08-01T00:00Z", "e1", "e2", 1),
        _pair_row("2026-08-02T00:00Z", "e2", "e1", 2),
        _pair_row("2026-08-03T00:00Z", "e1", "e2", 0),
    ]
    uniqueness = [
        _unique_row(ts) for ts in ("2026-07-31T00:00Z", "2026-08-01T00:00Z", "2026-08-02T00:00Z")
    ]
    totals = independence_totals(overlap, uniqueness)
    assert totals["overlap"] == [
        {
            "a": "e1",
            "b": "e2",
            "num_suspect": 3,
            "low_shared_urls": 3,
            "shared_urls": 3,
            "union_urls": 6,
            "num_queries": 30,
        }
    ]
    assert totals["uniqueness"] == [
        {"engine": "e1", "unique_urls": 2, "total_urls": 10, "unique_relevant_urls": 2}
    ]
    week = independence_totals(overlap, uniqueness, since="2026-08-02T00:00Z")
    assert week["overlap"][0]["num_queries"] == 20
    assert week["uniqueness"][0]["total_urls"] == 5


def test_compact_daily_keeps_totals_and_recent_rows():
    overlap = [
        _pair_row("2026-08-01T01:00Z", "e1", "e2", 1),
        _pair_row("2026-08-01T02:00Z", "e2", "e1", 2),
        _pair_row("2026-08-01T03:00Z", "e1", "e3", 3),
        _pair_row("2026-08-02T01:00Z", "e1", "e2", 4),
        _pair_row("2026-08-03T01:00Z", "e1", "e2", 5),
        _pair_row("2026-08-03T02:00Z", "e1", "e2", 6),
    ]
    uniqueness = [
        _unique_row(ts) for ts in ("2026-08-01T01:00Z", "2026-08-01T02:00Z", "2026-08-03T01:00Z")
    ]
    before = "2026-08-03T00:30Z"
    compact_overlap, compact_uniqueness = compact_daily(overlap, uniqueness, before=before)
    assert [(r["ts"], r["a"], r["b"], r["num_suspect"]) for r in compact_overlap] == [
        ("2026-08-01T00:00Z", "e1", "e2", 3),
        ("2026-08-01T00:00Z", "e1", "e3", 3),
        ("2026-08-02T00:00Z", "e1", "e2", 4),
        ("2026-08-03T01:00Z", "e1", "e2", 5),
        ("2026-08-03T02:00Z", "e1", "e2", 6),
    ]
    assert len(compact_uniqueness) == 2
    for since in ("", before):
        assert independence_totals(compact_overlap, compact_uniqueness, since=since) == (
            independence_totals(overlap, uniqueness, since=since)
        )
    assert compact_daily(compact_overlap, compact_uniqueness, before=before) == (
        compact_overlap,
        compact_uniqueness,
    )
