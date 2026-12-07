from needle.scholar.ids import (
    extract_arxiv,
    extract_doi,
    extract_ids,
    extract_mdpi,
    extract_pmcid,
    extract_pmid,
    extract_title,
    title_key,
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


def test_extract_mdpi_landing_path():
    assert extract_mdpi("https://mdpi.com/1648-9144/62/11/2267") == {"1648-9144/62/11/2267"}
    assert extract_mdpi("https://www.mdpi.com/1718-7729/33/11/679/htm") == {"1718-7729/33/11/679"}
    assert extract_mdpi("https://www.mdpi.com/2075-163X/16/1/05/pdf") == {"2075-163x/16/1/5"}
    assert extract_mdpi("https://www.mdpi.com/journal/plants") == set()


def test_extract_ids_match_dict_shows_mdpi_path():
    result = SearchResult(url="https://mdpi.com/2223-7747/15/22/3625", title="T", snippet="")
    assert extract_ids(result, snippet_chars=500).as_match_dict() == {
        "mdpi": ["2223-7747/15/22/3625"]
    }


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


def test_title_key_folds_case_punctuation_and_width():
    assert title_key("Kelp\u2010Mediated Parasite Removal, by Forage Fish.") == (
        "kelp mediated parasite removal by forage fish"
    )
    assert title_key("\uff21 Study") == "a study"
    assert title_key("") == ""


def test_extract_title_matches_the_title_alone_or_beside_a_site_name():
    gold = title_key("Kelp-Mediated Parasite Removal by Forage Fish")
    assert extract_title("Kelp-mediated parasite removal by forage fish", gold) == {gold}
    assert extract_title("Kelp\u2010Mediated Parasite Removal by Forage Fish - PMC", gold) == {gold}
    assert extract_title(
        "Kelp-Mediated Parasite Removal by Forage Fish | Ecology | Wiley", gold
    ) == {gold}
    assert extract_title("Ecology \u2014 Kelp-Mediated Parasite Removal by Forage Fish", gold) == {
        gold
    }


def test_extract_title_keeps_a_separator_that_is_part_of_the_gold_title():
    gold = title_key("Looking Back - What Teaching Materials Do Not Remember")
    assert extract_title("Looking Back - What Teaching Materials Do Not Remember | ACM", gold) == {
        gold
    }


def test_extract_title_rejects_a_title_that_only_contains_the_gold_title():
    gold = title_key("Kelp-Mediated Parasite Removal by Forage Fish")
    assert (
        extract_title("Correction to: Kelp-Mediated Parasite Removal by Forage Fish", gold) == set()
    )
    assert extract_title("Reply to Kelp-Mediated Parasite Removal by Forage Fish", gold) == set()
    assert extract_title("Kelp-Mediated Parasite Removal by Forage Fishes", gold) == set()
    assert extract_title("Parasite Removal by Forage Fish, Kelp-Mediated", gold) == set()
    assert extract_title("", gold) == set()


def test_extract_title_folds_width_before_it_looks_for_a_separator():
    gold = title_key("Kelp-Mediated Parasite Removal by Forage Fish")
    ascii_pipe = "Kelp-Mediated Parasite Removal by Forage Fish | PMC"
    assert extract_title(ascii_pipe, gold) == {gold}
    assert extract_title(ascii_pipe.replace("|", "\uff5c"), gold) == {gold}


def test_extract_title_handles_a_title_of_many_parts():
    gold = title_key("Kelp-Mediated Parasite Removal by Forage Fish")
    labels = " | ".join(f"label {i}" for i in range(500))
    assert extract_title(labels, gold) == set()
    assert extract_title(f"{labels} | Kelp-Mediated Parasite Removal by Forage Fish", gold) == {
        gold
    }
    assert extract_title(f"{labels} | Kelp-Mediated Parasite Removal | by Forage Fish", gold) == {
        gold
    }
    assert (
        extract_title(f"{labels} | on Kelp-Mediated Parasite Removal by Forage Fish", gold) == set()
    )


def test_extract_title_ignores_an_empty_gold_title():
    assert extract_title("anything", "") == set()


def test_extract_ids_match_dict_shows_a_title_match():
    gold = title_key("Kelp-Mediated Parasite Removal by Forage Fish")
    result = SearchResult(
        url="https://example.org/a/1", title="Kelp-Mediated Parasite Removal by Forage Fish"
    )
    assert extract_ids(result, snippet_chars=500, gold_title=gold).as_match_dict() == {
        "title": [gold]
    }
    assert extract_ids(result, snippet_chars=500).as_match_dict() == {}
