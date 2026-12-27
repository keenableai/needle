import itertools
from datetime import date
from html.parser import HTMLParser

from needle.finance.models import Filing, QuarterFact
from needle.finance.registries import RegistryClient

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_FULL_TEXT_URL = "https://efts.sec.gov/LATEST/search-index"

QUARTERLY_CONCEPTS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
CONCEPT_UNITS = {
    concept: "USD/shares" if field == "eps_diluted" else "USD"
    for field, concepts in QUARTERLY_CONCEPTS.items()
    for concept in concepts
}
QUARTER_FPS = frozenset({"Q1", "Q2", "Q3"})

SKIP_TAGS = {"script", "style", "svg", "noscript", "head", "title", "ix:header"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.parts.append(data)


def html_text(html: str) -> str:
    extractor = _TextExtractor()
    try:
        extractor.feed(html)
        extractor.close()
    except Exception:
        pass
    return " ".join(" ".join(extractor.parts).split())


def accession_periods(facts: dict) -> dict[str, tuple[str, str]]:
    periods: dict[str, tuple[str, str]] = {}
    for concept in CONCEPT_UNITS.keys() & facts.keys():
        units = (facts[concept] or {}).get("units") or {}
        for rows in units.values():
            if not isinstance(rows, list):
                continue
            for fact in rows:
                if fact.get("form") != "10-Q":
                    continue
                accn = str(fact.get("accn") or "")
                start = fact.get("start")
                end = fact.get("end")
                if not accn or not start or not end:
                    continue
                end_s = str(end)
                span_days = _span_days(str(start), end_s)
                if span_days is None or not 70 <= span_days <= 110:
                    continue
                filed = fact.get("filed")
                if filed:
                    lag = _span_days(end_s, str(filed))
                    if lag is None or lag < -5:
                        continue
                prev = periods.get(accn)
                if prev is None:
                    periods[accn] = (end_s, end_s)
                else:
                    periods[accn] = (min(prev[0], end_s), max(prev[1], end_s))
    return periods


def quarterly_facts(
    facts: dict,
    field: str,
    *,
    report_dates: dict[str, str] | None = None,
    accn_periods: dict[str, tuple[str, str]] | None = None,
) -> list[QuarterFact]:
    period_bounds = accn_periods if accn_periods is not None else accession_periods(facts)
    concept_by_key: dict[str, dict[tuple[int, str], list[tuple[str, float]]]] = {}
    all_ends_by_key: dict[tuple[int, str], set[str]] = {}

    for concept, unit in CONCEPT_UNITS.items():
        raw_rows = ((facts.get(concept, {}) or {}).get("units", {}) or {}).get(unit, [])
        by_key: dict[tuple[int, str], list[tuple[str, float]]] = {}
        for fact in raw_rows:
            fp = fact.get("fp")
            fy = fact.get("fy")
            val = fact.get("val")
            end = fact.get("end")
            start = fact.get("start")
            if fact.get("form") != "10-Q" or fp not in QUARTER_FPS or not fy or not end:
                continue
            if val is None or not start:
                continue
            end_s = str(end)
            span_days = _span_days(str(start), end_s)
            if span_days is None or not 70 <= span_days <= 110:
                continue
            accn = str(fact.get("accn") or "")
            filed = fact.get("filed")
            if accn and report_dates and accn in report_dates:
                if end_s != report_dates[accn]:
                    continue
            elif accn:
                bounds = period_bounds.get(accn)
                if bounds is None or end_s != bounds[1]:
                    continue
                if filed:
                    lag = _span_days(end_s, str(filed))
                    has_prior_comp = (_span_days(bounds[0], bounds[1]) or 0) >= 270
                    if lag is None or lag < -5 or (lag > 180 and not has_prior_comp):
                        continue
            elif filed:
                lag = _span_days(end_s, str(filed))
                if lag is None or not -5 <= lag <= 180:
                    continue
            try:
                end_year = date.fromisoformat(end_s).year
            except ValueError:
                continue
            fy_i = int(fy)
            if abs(end_year - fy_i) > 1:
                continue
            key = (fy_i, str(fp))
            by_key.setdefault(key, []).append((end_s, float(val)))
            all_ends_by_key.setdefault(key, set()).add(end_s)
        concept_by_key[concept] = by_key

    conflicting: set[tuple[int, str]] = set()
    key_bounds: dict[tuple[int, str], tuple[str, str]] = {}
    for key, ends in all_ends_by_key.items():
        ordered_ends = sorted(ends)
        if len(ordered_ends) > 1 and (_span_days(ordered_ends[0], ordered_ends[-1]) or 0) > 180:
            conflicting.add(key)
        else:
            key_bounds[key] = (ordered_ends[0], ordered_ends[-1])

    ordered_keys = sorted(key_bounds.items(), key=lambda item: item[0])
    for i, (earlier_key, (_, earlier_max_end)) in enumerate(ordered_keys):
        for later_key, (later_min_end, _) in ordered_keys[i + 1 :]:
            if earlier_max_end >= later_min_end:
                conflicting.add(earlier_key)
                conflicting.add(later_key)

    for concept in QUARTERLY_CONCEPTS[field]:
        valid: list[QuarterFact] = []
        for (fy_i, fp_s), entries in concept_by_key[concept].items():
            if (fy_i, fp_s) in conflicting:
                continue
            best_end, best_val = max(entries, key=lambda item: item[0])
            valid.append(QuarterFact(field=field, value=best_val, fy=fy_i, fp=fp_s, end=best_end))
        if valid:
            return sorted(valid, key=lambda f: f.end, reverse=True)
    return []


def _span_days(start: str, end: str) -> int | None:
    try:
        return (date.fromisoformat(end) - date.fromisoformat(start)).days
    except ValueError:
        return None


class EdgarClient(RegistryClient):
    async def filings(self, cik: int, *, forms: frozenset[str], limit: int = 40) -> list[dict]:
        payload = await self._get(SEC_SUBMISSIONS_URL.format(cik=int(cik)))
        recent = ((payload or {}).get("filings") or {}).get("recent") or {}
        accessions = recent.get("accessionNumber") or []
        matched = (
            {"adsh": adsh, "form": form, "filed": filed, "primary_doc": doc}
            for adsh, form, filed, doc in itertools.zip_longest(
                accessions,
                recent.get("form") or (),
                recent.get("filingDate") or (),
                recent.get("primaryDocument") or (),
                fillvalue="",
            )
            if adsh and form in forms
        )
        return list(itertools.islice(matched, limit))

    async def full_text_filings(
        self, terms: str, cik: int, *, start: str, end: str
    ) -> set[str] | None:
        params = {
            "q": terms,
            "ciks": f"{int(cik):010d}",
            "dateRange": "custom",
            "startdt": start,
            "enddt": end,
        }
        found: set[str] = set()
        offset = 0
        while True:
            payload = await self._get(SEC_FULL_TEXT_URL, params={**params, "from": offset})
            hits = (payload or {}).get("hits")
            total = (hits or {}).get("total") or {}
            if hits is None or total.get("relation") == "gte":
                return None
            page = [hit.get("_source") or {} for hit in hits.get("hits") or []]
            found |= {s["adsh"] for s in page if s.get("adsh")}
            offset += len(page)
            if not page or offset >= total.get("value", 0):
                return found

    async def document_text(self, filing: Filing) -> str | None:
        if not filing.primary_doc:
            return None
        html = await self._get_text(filing.doc_url)
        if html is None:
            return None
        return html_text(html) or None
