from needle.scholar.ids import (
    extract_arxiv,
    extract_doi,
    extract_ids,
    extract_mdpi,
    extract_pmcid,
    extract_pmid,
    mdpi_number,
)
from needle.shared.search import SearchResult


def test_extract_arxiv_url_forms():
    assert extract_arxiv("https://arxiv.org/abs/2506.12345", "") == {"2506.12345"}
    assert extract_arxiv("https://arxiv.org/abs/2506.12345v3", "") == {"2506.12345"}
    assert extract_arxiv("https://arxiv.org/pdf/2506.12345", "") == {"2506.12345"}
    assert extract_arxiv("https://arxiv.org/pdf/2506.12345v2", "") == {"2506.12345"}
    assert extract_arxiv("https://arxiv.org/html/2506.12345v1", "") == {"2506.12345"}
    assert extract_arxiv("https://arxiv.org/abs/hep-th/9901001", "") == {"hep-th/9901001"}


def test_extract_arxiv_from_text_and_doi():
    assert extract_arxiv("https://example.com", "see arXiv:2506.12345 for details") == {
        "2506.12345"
    }
    assert extract_arxiv("https://doi.org/10.48550/arXiv.2506.12345", "") == {"2506.12345"}
    assert extract_arxiv("https://example.com/paper", "no id here") == set()


def test_extract_arxiv_collects_all_ids():
    text = "compare arXiv:2506.11111 with arXiv:2506.22222"
    assert extract_arxiv("https://example.com", text) == {"2506.11111", "2506.22222"}


def test_extract_pmid():
    assert extract_pmid("https://pubmed.ncbi.nlm.nih.gov/12345678", "") == {"12345678"}
    assert extract_pmid("https://www.ncbi.nlm.nih.gov/pubmed/999", "") == {"999"}
    assert extract_pmid("https://europepmc.org/article/MED/42342999", "") == {"42342999"}
    assert extract_pmid("https://x.com", "PMID: 12345678 in text") == {"12345678"}
    assert extract_pmid("https://x.com", "nothing") == set()


def test_extract_pmcid():
    assert extract_pmcid("https://pmc.ncbi.nlm.nih.gov/articles/PMC7654321") == {"7654321"}
    assert extract_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7654321/") == {"7654321"}
    assert extract_pmcid("https://europepmc.org/article/PMC/PMC13294337") == {"13294337"}
    assert extract_pmcid("https://x.com") == set()


def test_extract_doi():
    assert extract_doi("https://doi.org/10.1038/S41586-021", "") == {"10.1038/s41586-021"}
    assert extract_doi("https://journal.example/10.1234/abc.def", "") == {"10.1234/abc.def"}
    assert extract_doi("https://x.com", "cite 10.1234/xyz.") == {"10.1234/xyz"}
    assert extract_doi("https://x.com", "no doi") == set()


def test_extract_doi_collects_all_ids():
    text = "see 10.1234/first, also 10.5678/second."
    assert extract_doi("https://x.com", text) == {"10.1234/first", "10.5678/second"}


def test_extract_doi_strips_publisher_suffix():
    assert extract_doi(
        "https://www.frontiersin.org/articles/10.3389/fimmu.2026.1856481/full", ""
    ) == {"10.3389/fimmu.2026.1856481"}
    assert extract_doi("https://onlinelibrary.wiley.com/doi/epdf/10.1002/etc.4890", "") == {
        "10.1002/etc.4890"
    }
    assert extract_doi("https://x.com/doi/10.1002/etc.4890/pdf", "") == {"10.1002/etc.4890"}
    assert extract_doi(
        "https://link.springer.com/content/pdf/10.1038/s41467-026-75970-1.pdf", ""
    ) >= {"10.1038/s41467-026-75970-1"}


def test_extract_doi_decodes_percent_encoded_url():
    assert extract_doi(
        "https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0348010", ""
    ) == {"10.1371/journal.pone.0348010"}


def test_extract_ids_caps_snippet():
    result = SearchResult(
        url="https://journal.example/article",
        title="A Paper",
        snippet="x" * 100 + " 10.1234/deep.buried",
    )
    ids = extract_ids(result, snippet_chars=50)
    assert ids.doi == set()
    ids_full = extract_ids(result, snippet_chars=0)
    assert ids_full.doi == {"10.1234/deep.buried"}


def test_extract_ids_match_dict():
    result = SearchResult(url="https://arxiv.org/abs/2506.12345", title="T", snippet="")
    ids = extract_ids(result, snippet_chars=500)
    assert ids.as_match_dict() == {"arxiv": ["2506.12345"]}


def test_mdpi_url_and_doi_share_a_number():
    assert extract_mdpi("https://mdpi.com/1648-9144/62/11/2267") == {"62112267"}
    assert extract_mdpi("https://www.mdpi.com/1718-7729/33/11/679/htm") == {"33110679"}
    assert extract_mdpi("https://www.mdpi.com/1422-0067/25/1/1") == {"25010001"}
    assert extract_mdpi("https://www.mdpi.com/1422-0067/26/22/11234/pdf") == {"262211234"}
    assert extract_mdpi("https://www.mdpi.com/journal/plants") == set()
    assert mdpi_number("10.3390/medicina62112267") == "62112267"
    assert mdpi_number("10.3390/ijms25010001") == "25010001"
    assert mdpi_number("10.1002/cam4.72541") is None


def test_extract_ids_match_dict_shows_mdpi_number():
    result = SearchResult(url="https://mdpi.com/2223-7747/15/22/3625", title="T", snippet="")
    assert extract_ids(result, snippet_chars=500).as_match_dict() == {"mdpi": ["15223625"]}


def test_extract_doi_publisher_path_adds_enclosed_doi():
    found = extract_doi("https://academic.oup.com/x/doi/10.1093/ehjdh/ztag109/8725358", "")
    assert "10.1093/ehjdh/ztag109" in found


def test_extract_doi_resolver_and_text_stay_exact():
    assert extract_doi("https://doi.org/10.1234/a/b", "") == {"10.1234/a/b"}
    assert extract_doi("", "see 10.1234/a/b") == {"10.1234/a/b"}
    assert extract_doi("https://doi.org/10.1234/foo.pdf", "") == {"10.1234/foo.pdf"}


def test_extract_doi_strips_trailing_punctuation():
    assert extract_doi("", "doi:10.1038/nature12373; PMID: 23925000") == {"10.1038/nature12373"}
    assert extract_doi("", "doi:10.1038/nature12373: a study") == {"10.1038/nature12373"}
    assert extract_doi("https://doi.org/10.1038/nature12373/", "") == {"10.1038/nature12373"}
    assert extract_doi("https://x.com/doi/10.1002/etc.4890/pdf/", "") == {"10.1002/etc.4890"}
