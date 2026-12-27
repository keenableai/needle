import calendar
import re
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from typing import Any

from needle.shared.search.base import USER_AGENT, HttpSearchClient

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_ENTITYDATA = "https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
GLEIF_API = "https://api.gleif.org/api/v1/lei-records"

COMPANY_CLASSES = {
    "Q4830453",
    "Q783794",
    "Q6881511",
    "Q891723",
    "Q18388277",
    "Q43229",
    "Q161726",
}

TIME_YEAR_RE = re.compile(r"([+-]?\d{1,4})-")
TIME_YMD_RE = re.compile(r"\+?(\d{1,4})-(\d{2})-(\d{2})")
YEAR_PRECISION = 9
MONTH_PRECISION = 10
DAY_PRECISION = 11

CEO_TITLE_RE = re.compile(
    r"(?<!deputy )(?<!deputy group )\b(?:ceos?|chief executives?)\b(?!(?: officers?)?(?:,? of\b| emerit))",
    re.IGNORECASE,
)
NOT_CURRENT_RE = re.compile(
    r"\b(?:former|ex|past|outgoing|incoming|designate|elect)\b|\b\d{4}\s?[-–—]\s?\d{4}\b",
    re.IGNORECASE,
)
NAME_SEPARATOR_RE = re.compile(r"[;&]|\band\b")
LINE_BREAK_TAGS = {"br", "li", "div", "p"}


def _datavalue(stmt: dict) -> Any:
    return (stmt.get("mainsnak") or {}).get("datavalue", {}).get("value")


def _entity_id(stmt: dict) -> str | None:
    v = _datavalue(stmt)
    return v.get("id") if isinstance(v, dict) else None


def _time_year(stmt: dict) -> int | None:
    v = _datavalue(stmt)
    t = v.get("time") if isinstance(v, dict) else None
    if t:
        m = TIME_YEAR_RE.search(t)
        if m:
            return abs(int(m.group(1)))
    return None


def _string(stmt: dict) -> str | None:
    v = _datavalue(stmt)
    return v if isinstance(v, str) else None


def _quantity(stmt: dict) -> int | None:
    v = _datavalue(stmt)
    if isinstance(v, dict) and "amount" in v:
        try:
            return int(float(v["amount"]))
        except ValueError:
            return None
    return None


def _qual_year(stmt: dict, pcode: str) -> int | None:
    for q in (stmt.get("qualifiers") or {}).get(pcode, []):
        t = (q.get("datavalue") or {}).get("value", {})
        if isinstance(t, dict) and t.get("time"):
            m = TIME_YEAR_RE.search(t["time"])
            if m:
                return abs(int(m.group(1)))
    return None


def _time_span(qualifier: dict) -> tuple[date, date] | None:
    value = (qualifier.get("datavalue") or {}).get("value")
    if not isinstance(value, dict):
        return None
    m = TIME_YMD_RE.search(value.get("time") or "")
    if m is None or int(m.group(1)) < 1:
        return None
    year, month, day = map(int, m.groups())
    precision = value.get("precision", DAY_PRECISION)
    try:
        if precision < YEAR_PRECISION:
            years = 10 ** (YEAR_PRECISION - precision)
            first = year // years * years
            return date(max(first, 1), 1, 1), date(min(first + years - 1, 9999), 12, 31)
        if precision < MONTH_PRECISION or month == 0:
            return date(year, 1, 1), date(year, 12, 31)
        if precision < DAY_PRECISION or day == 0:
            return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        return date(year, month, day), date(year, month, day)
    except ValueError:
        return None


def _in_effect(stmt: dict, today: date) -> bool:
    qualifiers = stmt.get("qualifiers") or {}
    for q in qualifiers.get("P580", []):
        span = _time_span(q)
        if span is not None and span[0] > today:
            return False
    for q in qualifiers.get("P582", []):
        if q.get("snaktype") == "novalue":
            continue
        span = _time_span(q)
        if span is None or span[1] < today:
            return False
    return True


def _current_statements(claims: dict, pcode: str) -> list[dict]:
    today = datetime.now(UTC).date()
    live = [
        stmt
        for stmt in claims.get(pcode, [])
        if stmt.get("rank") != "deprecated" and _in_effect(stmt, today)
    ]
    return sorted(live, key=lambda stmt: stmt.get("rank") != "preferred")


def current_ceo(claims: dict) -> tuple[str | None, int | None]:
    candidates = [
        (stmt.get("rank") == "preferred", _qual_year(stmt, "P580"), pid)
        for stmt in _current_statements(claims, "P169")
        if (pid := _entity_id(stmt))
    ]
    preferred = [c for c in candidates if c[0]]
    pool = preferred or candidates
    if not pool or (not preferred and any(year is None for _, year, _ in pool)):
        return None, None
    _, year, pid = max(pool, key=lambda c: (c[1] or 0, c[2]))
    return pid, year


class _KeyPeopleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._in_label = False
        self._in_key_people = False
        self._label = ""
        self.key_people = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"sup", "style"}:
            self._skip += 1
        elif tag == "th":
            self._in_label = True
            self._label = ""
        elif tag == "td":
            is_key_people = " ".join(self._label.split()).lower() == "key people"
            self._in_key_people = is_key_people and not self.key_people
            self._label = ""
        elif tag in LINE_BREAK_TAGS and self._in_key_people:
            self.key_people += "\n"

    def handle_endtag(self, tag: str) -> None:
        if tag in {"sup", "style"}:
            self._skip = max(0, self._skip - 1)
        elif tag == "th":
            self._in_label = False
        elif tag == "td":
            self._in_key_people = False

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_label:
            self._label += data
        elif self._in_key_people:
            self.key_people += " " + " ".join(data.split())


def _people_and_roles(line: str) -> list[tuple[str, str]]:
    if "(" not in line:
        name, _, role = line.partition(",")
        return [] if "," in role or ":" in line else [(name.strip(), role)]
    people: list[tuple[str, str]] = []
    names: list[str] = []
    text = ""
    depth = 0
    for char in line:
        if char == "(":
            if depth == 0:
                parts = [part.strip(" ,") for part in NAME_SEPARATOR_RE.split(text)]
                names = [part for part in parts if part] or names
                text = ""
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                people.extend((name, text) for name in names)
                text = ""
        else:
            text += char
    return people


def infobox_ceos(page_html: str) -> list[str]:
    parser = _KeyPeopleParser()
    parser.feed(page_html)
    parser.close()
    lines = re.sub(r"\s*\n\s*\(", " (", parser.key_people).splitlines()
    return [
        name
        for line in lines
        for name, role in _people_and_roles(" ".join(line.split()))
        if name and CEO_TITLE_RE.search(role) and not NOT_CURRENT_RE.search(role)
    ]


def founded_years(claims: dict) -> list[int]:
    years = (_time_year(stmt) for stmt in _current_statements(claims, "P571"))
    return list(dict.fromkeys(y for y in years if y))


def website(claims: dict) -> str | None:
    for stmt in _current_statements(claims, "P856"):
        url = _string(stmt)
        if url:
            return url
    return None


def employees(claims: dict) -> tuple[int | None, int | None]:
    best, best_year = None, -1
    for stmt in claims.get("P1128", []):
        count = _quantity(stmt)
        if count is None:
            continue
        year = _qual_year(stmt, "P585") or 0
        if year >= best_year:
            best, best_year = count, year
    return best, (best_year if best_year > 0 else None)


def lei(claims: dict) -> str | None:
    for stmt in _current_statements(claims, "P1278"):
        value = _string(stmt)
        if value:
            return value
    return None


class RegistryClient(HttpSearchClient):
    default_headers = {"User-Agent": USER_AGENT}

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("max_concurrency", 4)
        super().__init__(**kwargs)

    async def _get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        payload, err = await self._request_json("GET", url, params=params, headers=headers)
        return None if err is not None else payload


class WikidataClient(RegistryClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._entities: dict[str, dict] = {}
        self._wikipedia_titles: dict[str, str] = {}

    async def entity(self, qid: str) -> dict:
        if qid in self._entities:
            return self._entities[qid]
        payload = await self._get(WIKIDATA_ENTITYDATA.format(qid=qid))
        entity = ((payload or {}).get("entities") or {}).get(qid) or {}
        claims = entity.get("claims", {})
        self._entities[qid] = claims
        title = ((entity.get("sitelinks") or {}).get("enwiki") or {}).get("title")
        if title:
            self._wikipedia_titles[qid] = title
        return claims

    async def wikipedia_ceos(self, qid: str) -> list[str]:
        title = self._wikipedia_titles.get(qid)
        if title is None:
            return []
        payload = await self._get(
            WIKIPEDIA_API,
            params={
                "action": "parse",
                "page": title,
                "prop": "text",
                "section": 0,
                "format": "json",
                "formatversion": 2,
            },
        )
        return infobox_ceos(((payload or {}).get("parse") or {}).get("text") or "")

    async def resolve(self, name: str) -> str | None:
        payload = await self._get(
            WIKIDATA_API,
            params={
                "action": "wbsearchentities",
                "search": name,
                "language": "en",
                "type": "item",
                "format": "json",
                "limit": 5,
            },
        )
        for hit in (payload or {}).get("search", []):
            qid = hit.get("id")
            if not qid:
                continue
            claims = await self.entity(qid)
            p31 = {_entity_id(s) for s in claims.get("P31", [])}
            if p31 & COMPANY_CLASSES or {"P1278", "P414", "P249"} & claims.keys():
                return qid
        return None

    async def labels_and_aliases(self, ids: list[str]) -> dict[str, tuple[str, list[str]]]:
        out: dict[str, tuple[str, list[str]]] = {}
        ids = [i for i in dict.fromkeys(ids) if i]
        for i in range(0, len(ids), 50):
            payload = await self._get(
                WIKIDATA_API,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(ids[i : i + 50]),
                    "props": "labels|aliases",
                    "languages": "en",
                    "format": "json",
                },
            )
            for qid, ent in ((payload or {}).get("entities") or {}).items():
                label = ((ent.get("labels") or {}).get("en") or {}).get("value")
                aliases = [
                    a["value"]
                    for a in ((ent.get("aliases") or {}).get("en") or [])
                    if a.get("value")
                ]
                if label:
                    out[qid] = (label, aliases)
        return out

    async def country_qid(self, claims: dict) -> str | None:
        for stmt in claims.get("P17", []):
            q = _entity_id(stmt)
            if q:
                return q
        for stmt in claims.get("P159", []):
            loc = _entity_id(stmt)
            if not loc:
                continue
            loc_claims = await self.entity(loc)
            for s2 in loc_claims.get("P17", []):
                q = _entity_id(s2)
                if q:
                    return q
        return None


class SecClient(RegistryClient):
    def __init__(self, *, timeout_s: float = 40.0, **kwargs: Any) -> None:
        super().__init__(timeout_s=timeout_s, **kwargs)
        self._tickers: list[dict] | None = None

    async def tickers(self, limit: int = 0) -> list[dict]:
        if self._tickers is None:
            payload = await self._get(SEC_TICKERS_URL)
            rows = payload.values() if isinstance(payload, dict) else (payload or [])
            out = []
            for row in rows:
                ticker = (row.get("ticker") or "").strip().upper()
                title = (row.get("title") or "").strip()
                if ticker and title:
                    out.append(
                        {"ticker": ticker, "title": title, "cik": int(row.get("cik_str", 0))}
                    )
            self._tickers = out
        return self._tickers[:limit] if limit > 0 else list(self._tickers)

    async def companyfacts(self, cik: int) -> dict | None:
        payload = await self._get(SEC_FACTS_URL.format(cik=int(cik)))
        facts = ((payload or {}).get("facts") or {}).get("us-gaap")
        return facts or None


class GleifClient(RegistryClient):
    async def lei_by_name(self, legal_name: str) -> str | None:
        payload = await self._get(
            GLEIF_API,
            params={"filter[entity.legalName]": legal_name, "page[size]": 5},
            headers={"Accept": "application/vnd.api+json"},
        )
        wanted = legal_name.strip().lower()
        for rec in (payload or {}).get("data") or []:
            attrs = rec.get("attributes") or {}
            record_name = ((attrs.get("entity") or {}).get("legalName") or {}).get("name", "")
            if record_name.strip().lower() == wanted:
                return attrs.get("lei") or rec.get("id")
        return None
