import re
from datetime import date, timedelta

from needle.finance.models import (
    QUARTERLY_FIELDS,
    Filing,
    QuarterFact,
    display_name,
    quarter_phrase,
)
from needle.shared.prompts import QUOTED_SPAN_RE, clean_llm_line, quoted_span, render_prompt

FILING_QUERY_TEMPLATE = "filing_query.jinja"
DOC_EXCERPT_OFFSET = 1500
DOC_EXCERPT_CHARS = 8000
MIN_DOC_CHARS = 3000
MIN_QUERY_WORDS = 3
FILINGDOC_SITE = "sec.gov"
DATE_WINDOW_DAYS = 45

ADSH_RE = re.compile(r"\d{10}-?\d{2}-?\d{6}")
XBRL_NAME_RE = re.compile(
    r"\b[a-z][a-z0-9-]*:[A-Z]\w*|\b[A-Z][a-z0-9]+[A-Z][\w.]*(?:Member|Axis)\b"
)
WORD_RE = re.compile(r"[a-z0-9]+")


def filings_query(company_title: str, fact: QuarterFact, syntax: str) -> str:
    name = display_name(company_title)
    spec = QUARTERLY_FIELDS[fact.field]
    if syntax == "quoted":
        return spec.template.format(name=f'"{name}"', quarter=quarter_phrase(fact))
    return spec.template.format(name=name, quarter=quarter_phrase(fact))


def doc_excerpt(text: str) -> str:
    if len(text) <= DOC_EXCERPT_OFFSET + DOC_EXCERPT_CHARS:
        return text[-DOC_EXCERPT_CHARS:]
    return text[DOC_EXCERPT_OFFSET : DOC_EXCERPT_OFFSET + DOC_EXCERPT_CHARS]


def build_filingdoc_prompt(filing: Filing, text: str) -> str:
    return render_prompt(
        __package__,
        FILING_QUERY_TEMPLATE,
        company=filing.company,
        form=filing.form,
        filed=filing.filed,
        text=doc_excerpt(text),
    )


def clean_filingdoc_query(text: str | None) -> str | None:
    return clean_llm_line(text, sentinel="NO_DISTINCT_QUERY")


def filingdoc_query_ok(query: str, *, filing: Filing, text: str) -> bool:
    if len(query.split()) < MIN_QUERY_WORDS:
        return False
    if ADSH_RE.search(query) or XBRL_NAME_RE.search(query):
        return False
    span = quoted_span(query)
    if span is None or not 2 <= len(span.split()) <= 8:
        return False
    return " ".join(span.lower().split()) in " ".join(text.lower().split())


def full_text_query(query: str, company: str) -> str:
    company_words = set(WORD_RE.findall(company.lower()))
    rest = [word.strip("“”") for word in QUOTED_SPAN_RE.sub(" ", query).split()]
    terms = [w for w in rest if not set(WORD_RE.findall(w.lower())) <= company_words]
    return " ".join(f'"{term}"' for term in [quoted_span(query), *terms])


def date_window(filed: str) -> tuple[str, str] | None:
    try:
        filed_date = date.fromisoformat(filed)
    except ValueError:
        return None
    width = timedelta(days=DATE_WINDOW_DAYS)
    return (filed_date - width).isoformat(), (filed_date + width).isoformat()


def filingdoc_syntax_query(base: str, syntax: str, *, filed: str) -> str:
    if syntax == "quoted":
        return base
    stripped = " ".join(base.replace('"', " ").split())
    if syntax == "site":
        return f"{stripped} site:{FILINGDOC_SITE}"
    if syntax == "date" and (window := date_window(filed)) is not None:
        return f"{stripped} after:{window[0]} before:{window[1]}"
    return stripped
