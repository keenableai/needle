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
CONCEPT_UNITS = {"eps_diluted": "USD/shares"}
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


def quarterly_facts(facts: dict, field: str) -> list[QuarterFact]:
    unit = CONCEPT_UNITS.get(field, "USD")
    for concept in QUARTERLY_CONCEPTS[field]:
        raw_rows = ((facts.get(concept, {}) or {}).get("units", {}) or {}).get(unit, [])
        candidates: list[tuple[int, str, str, str, float]] = []
        max_end_by_accn: dict[str, str] = {}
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
            span_days = _span_days(start, end)
            if span_days is None or not 70 <= span_days <= 110:
                continue
            filed = fact.get("filed")
            if filed:
                lag = _span_days(str(end), str(filed))
                if lag is None or not -5 <= lag <= 180:
                    continue
            accn = str(fact.get("accn") or "")
            end_s = str(end)
            if accn and end_s > max_end_by_accn.get(accn, ""):
                max_end_by_accn[accn] = end_s
            candidates.append((int(fy), str(fp), end_s, accn, float(val)))
        if not candidates:
            continue
        by_key: dict[tuple[int, str], list[tuple[str, float]]] = {}
        for fy_i, fp_s, end_s, accn, val_f in candidates:
            if accn and end_s != max_end_by_accn[accn]:
                continue
            try:
                end_year = date.fromisoformat(end_s).year
            except ValueError:
                continue
            if abs(end_year - fy_i) > 1:
                continue
            by_key.setdefault((fy_i, fp_s), []).append((end_s, val_f))
        best: dict[tuple[int, str], QuarterFact] = {}
        for (fy_i, fp_s), entries in by_key.items():
            ends = sorted({e for e, _ in entries})
            if len(ends) > 1 and (_span_days(ends[0], ends[-1]) or 0) > 180:
                continue
            best_end, best_val = max(entries, key=lambda item: item[0])
            best[(fy_i, fp_s)] = QuarterFact(
                field=field, value=best_val, fy=fy_i, fp=fp_s, end=best_end
            )
        ordered = sorted(best.values(), key=lambda f: (f.fy, f.fp))
        inverted: set[tuple[int, str]] = set()
        for i, earlier in enumerate(ordered):
            for later in ordered[i + 1 :]:
                if earlier.end >= later.end:
                    inverted.add((earlier.fy, earlier.fp))
                    inverted.add((later.fy, later.fp))
        valid = [f for f in ordered if (f.fy, f.fp) not in inverted]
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
