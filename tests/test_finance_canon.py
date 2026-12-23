import pytest

from needle.finance.canon import (
    FIELD_TYPES,
    gold_in_text,
    registrable_domain,
    squad_norm,
    strip_legal,
    text_amounts,
    text_years,
)
from needle.finance.models import cues_for


def test_squad_norm_replaces_punctuation_with_spaces():
    assert squad_norm("Coca-Cola, Inc.") == "coca cola inc"
    assert squad_norm("  The  NVIDIA   Corp ") == "nvidia corp"


def test_strip_legal_drops_suffix_tokens():
    assert strip_legal("Apple Inc.") == "apple"
    assert strip_legal("Berkshire Hathaway Holdings Group") == "berkshire hathaway"


def test_registrable_domain():
    assert registrable_domain("https://www.nvidia.com/en-us/") == "nvidia.com"
    assert registrable_domain("http://investor.apple.com/faq") == "apple.com"
    assert registrable_domain("nvidia.com") == "nvidia.com"
    assert registrable_domain("https://www.bbc.co.uk/news") == "bbc.co.uk"
    assert registrable_domain("shop.example.com.au") == "example.com.au"
    assert registrable_domain("https://www.gov.uk/") == "www.gov.uk"


def test_text_years_word_boundaries():
    assert text_years("founded in 1993, revised 2026") == {1993, 2026}
    assert text_years("id 19935 and 020261") == set()


def test_text_amounts_with_scales():
    assert text_amounts("revenue of $416.16 billion") == [416.16e9]
    assert text_amounts("34,000 employees") == [34000.0]
    assert 130.5e9 in text_amounts("$130.5B in FY2025")


def test_text_amounts_preserves_negative_signs_and_accounting_parentheses():
    assert text_amounts("net loss of -2.3 billion") == [-2.3e9]
    assert text_amounts("net loss of -$2.3 billion") == [-2.3e9]
    assert text_amounts("net loss of $-2.3 billion") == [-2.3e9]
    assert text_amounts("net loss of ($2.3 billion)") == [-2.3e9]
    assert text_amounts("net loss of (2.3 billion)") == [-2.3e9]
    assert gold_in_text("money", -2.3e9, text="reported a net loss of ($2.3 billion)")
    assert not gold_in_text("money", -2.3e9, text="reported net income of $2.3 billion")


def test_text_amounts_negates_prose_loss_phrases():
    assert text_amounts("reported a net loss of $73.1M and cash of $520.0M") == [-73.1e6, 520.0e6]
    assert text_amounts("Net loss: $73.1 million") == [-73.1e6]
    assert text_amounts("net loss was USD 73.13 million") == [-73.13e6]
    assert text_amounts("Net income (loss) was a loss of $73.1M") == [-73.1e6]
    assert text_amounts("net loss (GAAP) of $12.8 million") == [-12.8e6]
    assert text_amounts("operating loss of $5.1 million") == [-5.1e6]
    assert text_amounts("diluted loss per share of $0.65") == [-0.65]
    assert gold_in_text(
        "money", -73_127_000, text="recording revenue of $0 and a net loss of $73.1M"
    )
    assert gold_in_text("money", -12_814_000, text="reported a net loss of $12.8 million for Q2")
    assert not gold_in_text("money", 73_127_000, text="reported a net loss of $73.1M")
    assert not gold_in_text("money", -520_000_000, text="net loss of $73.1M and cash of $520.0M")
    assert not gold_in_text("money", -4_000_000, text="net loss of $73.1M, versus revenue of $4M")
    assert not gold_in_text("money", -500_000_000, text="Net loss of $73.1M. Revenue was $500M.")
    assert gold_in_text("money", -12_000_000, text="net loss of €12 million")
    assert not gold_in_text("money", 12_000_000, text="net loss of €12 million")
    assert not gold_in_text("money", -125_000_000, text="reported a net loss of $125")
    assert not gold_in_text("money", -125_000_000, text="reported a net loss of ($125)")
    assert gold_in_text("money", -125, text="reported a net loss of $125")
    assert gold_in_text("money", -458_000_000, text="Amounts in millions\nNet loss ($458) ($312)")
    assert gold_in_text("money", -5_100_000, text="Q2 net loss $5.1 million")
    assert not gold_in_text("money", 5_100_000, text="Q2 net loss $5.1 million")
    assert not gold_in_text("money", -125_000_000, text="reported a net loss of $(125)")
    assert gold_in_text("money", -125, text="reported a net loss of US$125")
    assert not gold_in_text("money", 125_000_000, text="reported a net loss of US$125")
    assert gold_in_text("money", 7_000_000, text="Net loss ($3M) $7M")
    assert gold_in_text("money", 312_000_000, text="Net loss ($458) $312 million")


def test_text_amounts_ignores_range_hyphens_and_bare_parentheses():
    assert text_amounts("revenue between $10-15 billion") == [10.0, 15e9]
    assert text_amounts("guidance of 1.5-2.0 billion") == [1.5, 2e9]
    assert text_amounts("see note (3) for details") == [3.0]
    assert text_amounts("(2024) annual report") == [2024.0]
    assert gold_in_text("money", 15e9, text="revenue between $10-15 billion")


def test_person_exact_and_nickname():
    assert gold_in_text("person", "Jensen Huang", text="Nvidia CEO Jensen Huang announced")
    assert gold_in_text("person", "Timothy Donald Cook", text="Apple chief executive Tim Cook said")
    assert not gold_in_text("person", "Jensen Huang", text="Lisa Su of AMD presented")
    assert not gold_in_text("person", "Ann Lee", text="the annual meeting agenda")


def test_person_alias_forms():
    assert gold_in_text(
        "person", "William Henry Gates III", ("Bill Gates",), text="Microsoft founder Bill Gates"
    )


def test_money_tenth_percent_band():
    assert gold_in_text("money", 416161000000, text="revenue of $416.16 billion in fiscal 2025")
    assert gold_in_text("money", 416161000000, text="reported $416.2B revenue")
    assert not gold_in_text("money", 416161000000, text="about $390 billion")
    assert not gold_in_text("money", 29_500_000, text="net income of $30 million")
    assert not gold_in_text("money", 416161000000, text="revenue of $410 billion")


def test_money_accepts_three_digit_rounding_only():
    assert gold_in_text("money", 28_857_000, text="net income of $28.9 million")
    assert not gold_in_text("money", 28_857_000, text="net income of $28.8 million")
    assert gold_in_text("money", 3_516_000_000, text="operating profit of $3.52 billion")
    assert not gold_in_text("money", 1_229_189_000, text="net income was $1.2 billion")
    assert not gold_in_text("money", 28_260_000, text="net income of $28 million")
    assert not gold_in_text("money", 28_857_000, text="net income of 28.9 thousand")


def test_money_currency_before_parenthesized_loss():
    eps = cues_for("eps_diluted")
    assert text_amounts("EPS of $(0.07)") == [-0.07]
    assert text_amounts("EPS $ (0.07) 0.44") == [-0.07, 0.44]
    assert gold_in_text("money", -0.07, text="GAAP diluted earnings per share of $(0.07)", cues=eps)
    assert not gold_in_text(
        "money", 0.07, text="GAAP diluted earnings per share of $(0.07)", cues=eps
    )


def test_money_scale_after_parenthesized_loss():
    text = "Operating loss of $(28.9) million"
    assert text_amounts(text) == [-28.9e6]
    assert gold_in_text("money", -28_857_000, text=text)
    assert not gold_in_text("money", -28.9, text=text)


def test_money_matchers_survive_long_space_runs():
    assert text_amounts("(" + " " * 400 + "-" + " " * 400 + "x $5") == [5.0]
    assert not gold_in_text("money", 5e6, text="Revenue |" + " " * 1500 + "N/A")
    assert not gold_in_text("money", 5e6, text="Revenue |" + " \n" * 800 + "N/A")
    assert gold_in_text("money", 801e6, text="Net income |" + " " * 250 + "801")


def test_eps_cues_need_earnings_context_for_common_share():
    eps = cues_for("eps_diluted")
    text = "Diluted net earnings (loss) attributable to stockholders per\ncommon share $ 0.15 0.47"
    assert gold_in_text("money", 0.15, text=text, cues=eps)
    text = "Diluted (loss) income per common share attributable to Sphere $ (1.07)"
    assert gold_in_text("money", -1.07, text=text, cues=eps)
    assert gold_in_text("money", 1.96, text="$4.1 billion, or $1.96 per diluted share", cues=eps)
    text = "| Net Income Attributable to PepsiCo per Common Share | | | Diluted | $ 1.70 | 1.33 |"
    assert gold_in_text("money", 1.7, text=text, cues=eps)
    text = "The board declared a quarterly cash dividend of $0.15 per common share"
    assert not gold_in_text("money", 0.15, text=text, cues=eps)
    text = "Weighted-average diluted shares: 120 million. Cash dividend per common share: $0.15."
    assert not gold_in_text("money", 0.15, text=text, cues=eps)


def test_numeric_band_keeps_fifteen_percent():
    cues = ("employees",)
    assert gold_in_text("numeric_band", 36000, text="about 31,000 employees", cues=cues)
    assert not gold_in_text("numeric_band", 36000, text="about 30,000 employees", cues=cues)


def test_money_table_reading_scales_bare_figures():
    assert gold_in_text("money", 801e6, text="Operating income 801 723")
    assert gold_in_text("money", 185_808_000, text="Net income 185,808 172,114")
    assert gold_in_text("money", 2_598_000_000, text="Operating Income - (d)\n\n2,598")
    assert not gold_in_text("money", 801e6, text="Operating income 801.9 723")
    eps = cues_for("eps_diluted")
    assert not gold_in_text("money", -3.98, text="Diluted (3.98) (1.02)", cues=eps)
    assert gold_in_text("money", -3.98, text="Diluted EPS (3.98) (1.02)", cues=eps)
    assert not gold_in_text("money", 801e6, text="801 723", cues=cues_for("operating_income"))


def test_money_table_reading_needs_money_context_and_no_scale_word():
    assert not gold_in_text("money", 801e6, text="The company has 801 employees")
    assert gold_in_text("money", 801e6, text="(in millions) Q3 2026\n801 723")
    assert gold_in_text("money", 801e6, text="Total revenues | 801 | 723")
    assert not gold_in_text("money", 1.5e6, text="Revenue was $1.5 billion")
    assert not gold_in_text("money", 801e3, text="Net income of 801 million")
    assert not gold_in_text("money", 2.5e6, text="Revenue 2.5B")
    assert not gold_in_text("money", 1.5e6, text="Revenue was $1.5 billion.")
    assert gold_in_text("money", 1.5e9, text="Revenue was $1.5 billion")
    assert gold_in_text("money", -69.7e6, text="Operating loss of $(69.7) million for Q1")


def test_money_table_reading_parenthesized_losses():
    assert gold_in_text("money", -458e6, text="Net loss (458) (312)")
    assert not gold_in_text("money", 458e6, text="Net loss (458) (312)")
    eps = cues_for("eps_diluted")
    assert gold_in_text("money", -3.98, text="Diluted EPS $(3.98) $(1.02)", cues=eps)
    assert not gold_in_text("money", -3.98, text="Diluted $(3.98) $(1.02)", cues=eps)


def test_money_table_reading_scales_thousands_figures_over_one_million():
    assert gold_in_text("money", 1_023_338_000, text="Operating income | $ 1,023,338 | $ 1,411,790")
    assert gold_in_text("money", 2_244_714_000, text="OPERATING INCOME | 2,493,547 | 2,244,714")
    assert gold_in_text("money", -1_439_933_000, text="Operating loss (1,439,933) (839,982)")
    assert gold_in_text("money", 1_023_338_000, text="Operating income 1023338 1411790")
    assert gold_in_text(
        "money",
        1_023_338_000,
        text="(In thousands, except per share data)\nOperating income $1,023,338",
    )
    assert gold_in_text(
        "money", 2_500_000_000, text="(in thousands)\nRevenue from customers | $2,500,000"
    )
    assert not gold_in_text(
        "money", 2_500_000_000, text="(in thousands)\nNumber of customers | 2,500,000"
    )
    assert not gold_in_text("money", 1_023_338_000_000, text="Operating income | 1,023,338")
    assert not gold_in_text("money", 4_866_000_000, text="Operating income | 4,866,000,0")
    assert not gold_in_text("money", 2_500_000_000, text="revenue | 2,500,000 shares")
    assert not gold_in_text(
        "money", 1_023_338_000, text="Operating income was $1,023,338 for the quarter"
    )
    assert not gold_in_text(
        "money",
        1_023_338_000,
        text="Results | Acme Operating income exceeded $1,023,338 for the quarter",
    )
    assert not gold_in_text(
        "money",
        2_500_000_000,
        text="Net income | $18,000\nWeighted-average shares outstanding | 2,500,000",
    )


def test_money_table_reading_skips_years_percentages_and_fractions():
    assert not gold_in_text("money", 2_024_000, text="fiscal 2024 results")
    assert not gold_in_text("money", 2_024_000_000, text="fiscal 2024 results")
    assert not gold_in_text("money", 12e6, text="margin grew 12% year over year")
    assert not gold_in_text("money", 12e6, text="margin grew 12 percent")
    assert not gold_in_text("money", 3e9, text="shares trade at 3x sales")
    assert not gold_in_text("money", 2_500_000_000, text="revenue 2,500,000 units")
    assert not gold_in_text("money", 500_000, text="EPS of 0.5 per share")


def test_amount_match_skips_bare_years():
    assert not gold_in_text("money", 2000, text="the fee schedule as of 2026")
    assert not gold_in_text("numeric_band", 2000, text="annual report (2024)")
    assert gold_in_text("money", 2000, text="a fee of $2,000")
    assert gold_in_text("money", 2000, text="a fee of 2 thousand dollars")
    assert gold_in_text("numeric_band", 2000, text="operates 2,024 stores")
    assert text_amounts("(2024) annual report") == [2024.0]
    assert text_amounts("(2024) annual report", skip_year_like=True) == []


def test_numeric_band_requires_cue():
    cues = ("employee", "employees", "headcount")
    assert gold_in_text(
        "numeric_band", 36000, text="NVIDIA has about 34,000 employees worldwide", cues=cues
    )
    assert not gold_in_text("numeric_band", 36000, text="raised $34,000 in funding", cues=cues)
    assert not gold_in_text(
        "numeric_band", 36000, text="NVIDIA has about 20,000 employees", cues=cues
    )


def test_year_requires_cue():
    cues = ("founded", "established")
    assert gold_in_text("year", 1993, text="Nvidia was founded in 1993", cues=cues)
    assert not gold_in_text("year", 1993, text="revenue peaked in 1993", cues=cues)
    assert not gold_in_text("year", 1993, text="founded in 1995", cues=cues)


def test_country_phrases_aliases_and_short_forms():
    aliases = ("USA", "US", "U.S.", "America")
    assert gold_in_text(
        "country", "United States of America", aliases, text="based in Santa Clara, United States"
    )
    assert gold_in_text("country", "United States of America", aliases, text="a US-based company")
    assert gold_in_text("country", "United States of America", aliases, text="a U.S. company")
    assert not gold_in_text(
        "country", "United States of America", aliases, text="trust us on this one"
    )
    assert not gold_in_text(
        "country",
        "United States of America",
        ("the States",),
        text="operates stores in all 50 states",
    )


def test_domain_matches_result_url_or_text():
    assert gold_in_text("domain", "nvidia.com", text="", url="https://www.nvidia.com/about")
    assert gold_in_text("domain", "nvidia.com", text="visit nvidia.com for details", url="")
    assert not gold_in_text("domain", "nvidia.com", text="visit amd.com", url="https://amd.com")
    assert gold_in_text("domain", "bbc.co.uk", text="", url="https://www.bbc.co.uk/news/live")


def test_domain_text_match_respects_boundaries():
    assert not gold_in_text("domain", "nvidia.com", text="deals at notnvidia.com today", url="")
    assert not gold_in_text("domain", "nvidia.com", text="see nvidia.community forum", url="")
    assert gold_in_text("domain", "nvidia.com", text="Visit NVIDIA.com.", url="")
    assert gold_in_text("domain", "nvidia.com", text="found at investor.nvidia.com/reports", url="")


def test_exact_id_ticker_case_sensitive_word_boundary():
    assert gold_in_text("exact_id", "AAPL", text="(NASDAQ: AAPL)")
    assert gold_in_text("exact_id", "GM", text="GM shares rose")
    assert not gold_in_text("exact_id", "AAPL", text="aapl lowercase mention")
    assert not gold_in_text("exact_id", "GM", text="a gmail programme")


def test_exact_id_lei_substring():
    lei = "549300MLUDYVRQOOXS22"
    assert gold_in_text("exact_id", lei, text=f"LEI: {lei}")
    assert gold_in_text("exact_id", lei, text="lei 549300 MLUDYVRQOOXS22 registered")
    assert not gold_in_text("exact_id", lei, text="LEI: 549300MLUDYVRQOOXS99")


def test_exact_id_accession_matches_in_url_and_dashed_text():
    adsh = "000000497725000067"
    url = "https://www.sec.gov/Archives/edgar/data/497/000000497725000067/x.htm"
    assert gold_in_text("exact_id", adsh, text="no accession here", url=url)
    assert gold_in_text("exact_id", adsh, text="Accession No. 0000004977-25-000067", url="")
    assert not gold_in_text("exact_id", adsh, text="unrelated filing", url="https://example.com")


def test_entity_token_boundaries():
    assert gold_in_text("entity", "Apple Inc.", text="Apple company overview")
    assert not gold_in_text("entity", "Cook Industries", text="cooking supplies wholesale")


def test_unknown_field_type_raises():
    with pytest.raises(ValueError):
        gold_in_text("bogus", "x", text="x")


def test_field_types_allowlist_matches_dispatch():
    for field_type in FIELD_TYPES:
        gold_in_text(field_type, "1993", text="some text 1993")
