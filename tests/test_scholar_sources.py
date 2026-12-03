import ssl
from datetime import UTC, datetime

import httpx
import pytest

from needle.scholar.models import age_bucket, coarse_domain
from needle.scholar.sources import (
    ARXIV_API,
    ARXIV_OAI,
    ArxivClient,
    EuropePmcClient,
    _norm_arxiv_id,
    _norm_doi,
    _parse_dt,
    parse_arxiv_atom,
    parse_arxiv_oai,
    parse_epmc_result,
)
from needle.shared.search.base import SourceError

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2506.12345v2</id>
    <title>SmoothQuant:  Accurate and
      Efficient Quantization</title>
    <summary>We propose a method.</summary>
    <published>2026-06-28T17:59:59Z</published>
    <arxiv:doi>10.48550/ARXIV.2506.12345</arxiv:doi>
    <arxiv:primary_category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v1</id>
    <title>Old Style Identifier</title>
    <summary>Abstract text.</summary>
    <published>1999-01-04T00:00:00Z</published>
    <arxiv:primary_category term="hep-th"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2506.99999v1</id>
    <title>No Abstract Entry</title>
    <published>2026-06-28T00:00:00Z</published>
  </entry>
</feed>
"""


def test_parse_arxiv_atom():
    papers = parse_arxiv_atom(ATOM)
    assert len(papers) == 2
    first, second = papers
    assert first.arxiv_id == "2506.12345"
    assert first.title == "SmoothQuant: Accurate and Efficient Quantization"
    assert first.doi == "10.48550/arxiv.2506.12345"
    assert first.published == datetime(2026, 6, 28, 17, 59, 59, tzinfo=UTC)
    assert first.url == "https://arxiv.org/abs/2506.12345"
    assert first.domain == "computer science"
    assert first.ids == {"arxiv": "2506.12345", "doi": "10.48550/arxiv.2506.12345"}
    assert second.arxiv_id == "hep-th/9901001"
    assert second.domain == "physical sciences"
    assert second.doi is None


def test_parse_arxiv_atom_bad_xml():
    assert parse_arxiv_atom("not xml") == []
    assert parse_arxiv_atom("") == []


def test_norm_arxiv_id():
    assert _norm_arxiv_id("http://arxiv.org/abs/2506.12345v2") == "2506.12345"
    assert _norm_arxiv_id("https://arxiv.org/abs/2506.12345") == "2506.12345"
    assert _norm_arxiv_id("http://arxiv.org/abs/hep-th/9901001v11") == "hep-th/9901001"
    assert _norm_arxiv_id("https://example.com/paper") is None
    assert _norm_arxiv_id(None) is None


def test_norm_doi():
    assert _norm_doi("https://doi.org/10.1038/S41586") == "10.1038/s41586"
    assert _norm_doi("doi:10.1038/x") == "10.1038/x"
    assert _norm_doi("10.1038/x") == "10.1038/x"
    assert _norm_doi("") is None
    assert _norm_doi("https://doi.org/") is None


def test_parse_dt():
    assert _parse_dt("2026-06-28") == datetime(2026, 6, 28, tzinfo=UTC)
    assert _parse_dt("2026-06-28T17:59:59Z") == datetime(2026, 6, 28, 17, 59, 59, tzinfo=UTC)
    assert _parse_dt("junk") is None
    assert _parse_dt(None) is None


def _epmc(**overrides):
    rec = {
        "title": "Survival in  mice.",
        "abstractText": "We studied\nsurvival.",
        "firstPublicationDate": "2026-06-10",
        "pmcid": "PMC7654321",
        "pmid": "12345678",
        "doi": "10.1234/ABC",
    }
    rec.update(overrides)
    return rec


def test_parse_epmc_result():
    paper = parse_epmc_result(_epmc())
    assert paper is not None
    assert paper.suite == "europepmc"
    assert paper.title == "Survival in mice."
    assert paper.abstract == "We studied survival."
    assert paper.pmcid == "7654321"
    assert paper.pmid == "12345678"
    assert paper.doi == "10.1234/abc"
    assert paper.url == "https://europepmc.org/article/PMC/PMC7654321"
    assert paper.published == datetime(2026, 6, 10, tzinfo=UTC)
    assert paper.ids == {"doi": "10.1234/abc", "pmid": "12345678"}


def test_parse_epmc_result_rejects_incomplete():
    assert parse_epmc_result(_epmc(pmcid=None)) is None
    assert parse_epmc_result(_epmc(abstractText="")) is None
    assert parse_epmc_result(_epmc(firstPublicationDate=None)) is None
    paper = parse_epmc_result(_epmc(pmid=None, doi=None))
    assert paper is not None
    assert paper.pmid is None
    assert paper.doi is None
    assert paper.ids == {}


def test_coarse_domain():
    assert coarse_domain("cs.LG") == "computer science"
    assert coarse_domain("math.AT") == "physical sciences"
    assert coarse_domain("hep-th") == "physical sciences"
    assert coarse_domain("q-bio.NC") == "life sciences"
    assert coarse_domain("econ.EM") == "social sciences"
    assert coarse_domain("q-fin.PR") == "social sciences"
    assert coarse_domain("") == "physical sciences"


def test_age_bucket():
    now = datetime(2026, 7, 2, tzinfo=UTC)
    assert age_bucket(datetime(2026, 7, 1, tzinfo=UTC), now=now) == "7d"
    assert age_bucket(datetime(2026, 6, 25, tzinfo=UTC), now=now) == "7d"
    assert age_bucket(datetime(2026, 6, 10, tzinfo=UTC), now=now) == "30d"
    assert age_bucket(datetime(2025, 9, 1, tzinfo=UTC), now=now) == "1y"
    assert age_bucket(datetime(2020, 1, 1, tzinfo=UTC), now=now) == "older"
    assert age_bucket(datetime(2026, 7, 3, tzinfo=UTC), now=now) == "7d"


def _sending(response=None, err=None):
    async def _send(method, url, **kwargs):
        return response, 0.0, err

    return _send


async def test_arxiv_search_raises_on_transport_error():
    client = ArxivClient(delay_s=0)
    client._send = _sending(err={"error_type": "transport", "error_message": "ReadTimeout"})
    with pytest.raises(SourceError, match="arxiv: transport: ReadTimeout"):
        await client.search_domain("computer science", from_date="2026-06-01", to_date="2026-06-02")


async def test_arxiv_search_raises_on_http_error():
    client = ArxivClient(delay_s=0)
    client._send = _sending(response=httpx.Response(503, text="busy"))
    with pytest.raises(SourceError, match="arxiv: http_error: 503"):
        await client.search_domain("computer science", from_date="2026-06-01", to_date="2026-06-02")


async def test_arxiv_search_parses_ok_response():
    client = ArxivClient(delay_s=0)
    client._send = _sending(response=httpx.Response(200, text=ATOM))
    papers = await client.search_domain(
        "computer science", from_date="2026-06-01", to_date="2026-06-02"
    )
    assert len(papers) == 2


async def test_europepmc_recent_raises_on_http_error():
    client = EuropePmcClient()
    client._send = _sending(response=httpx.Response(500, text="oops"))
    with pytest.raises(SourceError, match="europepmc: http_error: 500"):
        await client.recent(from_date="2026-06-01", to_date="2026-06-02", n=5, seed=0)


async def test_europepmc_recent_resolves_mdpi_landing_path():
    client = EuropePmcClient()
    records = [
        _epmc(doi="10.3390/ijms25010001", pmcid="PMC1"),
        _epmc(doi="10.3390/plants15223625", pmcid="PMC2"),
        _epmc(doi="10.1234/abc", pmcid="PMC3"),
    ]
    landing = {
        "https://doi.org/10.3390/ijms25010001": "https://www.mdpi.com/1422-0067/25/1/1",
    }
    resolved = []

    async def fake_send(method, url, **kwargs):
        if "europepmc" in url:
            return httpx.Response(200, json={"resultList": {"result": records}}), 0.0, None
        resolved.append(url)
        if url in landing:
            return httpx.Response(302, headers={"location": landing[url]}), 0.0, None
        return None, None, {"error_type": "transport", "error_message": "down"}

    client._send = fake_send
    papers = await client.recent(from_date="2026-06-01", to_date="2026-06-02", n=5, seed=0)
    by_doi = {p.doi: p for p in papers}
    assert by_doi["10.3390/ijms25010001"].ids["mdpi"] == "1422-0067/25/1/1"
    assert "mdpi" not in by_doi["10.3390/plants15223625"].ids
    assert "mdpi" not in by_doi["10.1234/abc"].ids
    assert len(resolved) == 2


OAI = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <ListRecords>
    <record>
      <header><identifier>oai:arXiv.org:2606.00065</identifier><datestamp>2026-06-02</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2606.00065</id>
          <created>2026-06-01</created>
          <title>Fresh   Paper</title>
          <categories>cs.LG stat.ML</categories>
          <doi>10.1000/abc 10.1000/def</doi>
          <abstract>Some  abstract.</abstract>
        </arXiv>
      </metadata>
    </record>
    <record>
      <header><identifier>oai:arXiv.org:2004.03414</identifier><datestamp>2026-06-02</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2004.03414</id>
          <created>2026-06-01</created>
          <title>Revised Old Paper</title>
          <categories>econ.EM</categories>
          <abstract>New version of a 2020 paper.</abstract>
        </arXiv>
      </metadata>
    </record>
    <record>
      <header><identifier>oai:arXiv.org:2605.30672</identifier><datestamp>2026-06-02</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2605.30672</id>
          <created>2026-05-30</created>
          <title>Before Window</title>
          <categories>q-fin.GN</categories>
          <abstract>Created before the window.</abstract>
        </arXiv>
      </metadata>
    </record>
    <record>
      <header><identifier>oai:arXiv.org:2606.00066</identifier><datestamp>2026-06-02</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2606.00066</id>
          <created>2026-06-01</created>
          <title>No Abstract</title>
          <categories>cs.AI</categories>
        </arXiv>
      </metadata>
    </record>
  </ListRecords>
</OAI-PMH>
"""


def test_parse_arxiv_oai():
    papers = parse_arxiv_oai(OAI, from_date="2026-06-01", to_date="2026-06-02")
    assert [p.arxiv_id for p in papers] == ["2606.00065"]
    p = papers[0]
    assert p.title == "Fresh Paper"
    assert p.abstract == "Some abstract."
    assert p.published == datetime(2026, 6, 1, tzinfo=UTC)
    assert p.url == "https://arxiv.org/abs/2606.00065"
    assert p.domain == "computer science"
    assert p.doi == "10.1000/abc"
    assert parse_arxiv_oai("not xml", from_date="2026-06-01", to_date="2026-06-02") == []


def _sending_by_url(responses):
    calls = []

    async def _send(method, url, **kwargs):
        calls.append((url, kwargs.get("params")))
        return responses[url], 0.0, None

    return _send, calls


async def test_arxiv_search_falls_back_to_oai_on_406():
    client = ArxivClient(delay_s=0)
    client._send, calls = _sending_by_url(
        {ARXIV_API: httpx.Response(406, text=""), ARXIV_OAI: httpx.Response(200, text=OAI)}
    )
    papers = await client.search_domain(
        "social sciences", from_date="2026-06-01", to_date="2026-06-02"
    )
    assert [p.arxiv_id for p in papers] == ["2606.00065", "2606.00065"]
    assert client.oai_fallbacks == 1
    oai_calls = [params for url, params in calls if url == ARXIV_OAI]
    assert [p["set"] for p in oai_calls] == ["econ", "q-fin"]
    assert oai_calls[0]["from"] == "2026-06-02"
    assert oai_calls[0]["until"] == "2026-06-06"


async def test_arxiv_search_raises_when_oai_also_fails():
    client = ArxivClient(delay_s=0)
    client._send, _ = _sending_by_url(
        {ARXIV_API: httpx.Response(406, text=""), ARXIV_OAI: httpx.Response(503, text="busy")}
    )
    with pytest.raises(SourceError, match="arxiv: http_error: 503"):
        await client.search_domain("computer science", from_date="2026-06-01", to_date="2026-06-02")
    assert client.oai_fallbacks == 1


def test_arxiv_ssl_context_changes_cipher_set():
    default = {c["name"] for c in httpx.create_ssl_context().get_ciphers()}
    tuned = {c["name"] for c in ArxivClient.ssl_context.get_ciphers()}
    assert tuned and tuned < default
    assert ArxivClient.ssl_context.verify_mode == ssl.CERT_REQUIRED
