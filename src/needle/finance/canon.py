import re
import string
import unicodedata
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

import tldextract

LEGAL_SUFFIXES = frozenset(
    "incorporated inc corporation corp company co limited ltd llc plc gmbh ag sa nv se spa"
    " kk pte pty bv oyj ab as lp holding holdings group the".split()
)

RAW_COUNTRY_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "u.s.a.": "united states",
    "united states of america": "united states",
    "america": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom",
    "great britain": "united kingdom",
    "britain": "united kingdom",
    "uae": "united arab emirates",
    "prc": "china",
    "people's republic of china": "china",
    "republic of korea": "south korea",
    "korea": "south korea",
    "russian federation": "russia",
    "deutschland": "germany",
    "nederland": "netherlands",
    "holland": "netherlands",
}

PUNCT_TABLE = str.maketrans(dict.fromkeys(string.punctuation, " "))
ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
SCALE_WORDS = r"trillion|billion|million|thousand|tn|bn|mn|mm|[tbmk]"
AMOUNT_RE = re.compile(
    r"(?:(?P<paren_currency>[$€£¥])[ \t]*(?=\())?"
    r"(?P<paren>\()?[ \t]*(?P<sign_before>(?<![\d.,])-)?[ \t]*(?P<currency>[$€£¥])?"
    r"[ \t]*(?P<sign_after>(?<![\d.,])-)?[ \t]*"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"[ \t]*(?P<suffix>{SCALE_WORDS})?\b"
    rf"[ \t]*(?(paren)\)(?:[ \t]*(?P<paren_suffix>{SCALE_WORDS})\b)?)",
    re.IGNORECASE,
)
SPACE_RUN_RE = re.compile(r"[ \t]+")
AMOUNT_SCALES = {
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
TABLE_FIGURE_RE = re.compile(
    r"(?=\S)(?:(?<![\w.])|(?<=[A-Za-z])(?=[$€£¥]))([$€£¥]\s*+(?=\())?(\()?\s*+([$€£¥])?\s*+(-)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(\))?"
    rf"(?:\s*({'|'.join(sorted(AMOUNT_SCALES, key=len, reverse=True))})\b|(?![\w.]))"
    r"(?!\s*(?:%|percent\b|per cent\b|x\b|times\b))",
    re.IGNORECASE,
)
TABLE_COUNT_NOUN_RE = re.compile(
    r",\d|\s*(?:units?|shares?|employees?|headcount|customers?|users?|stores?|subscribers?|vehicles?|sq\.?\s*ft|acres?)\b",
    re.IGNORECASE,
)
TABLE_COUNT_LABEL_RE = re.compile(
    r"(?<!\bper\s)(?<!\bfrom\s)(?<!\bto\s)(?<!\bby\s)"
    r"\b(?:shares?|units?|employees?|headcount|customers?|users?|stores?|subscribers?|vehicles?|sq\.?\s*ft|acres?)\b",
    re.IGNORECASE,
)
MONEY_LINE_ITEM_RE = re.compile(
    r"\b(?:revenues?|sales|income|loss(?:es)?|earnings|profits?)\b",
    re.IGNORECASE,
)
THOUSANDS_HEADER_RE = re.compile(
    r"\b(?:in\s+thousands|000'?s)\b",
    re.IGNORECASE,
)
LEFT_CELL_DELIM_RE = re.compile(r"(?:\||<t[dh][^>]*>)\s*(?:[$€£¥]\s*)?$", re.IGNORECASE)
RIGHT_CELL_DELIM_RE = re.compile(r"^\s*(?:\||</t[dh]>)", re.IGNORECASE)
LEFT_ADJACENT_NUM_RE = re.compile(
    r"(?:^|[ \t|>])(?P<paren>\(\s*)?(?P<curr>[$€£¥]\s*)?(?P<neg>-)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d{3,})(?:\.\d+)?\s*(?(paren)\))"
    r"\s*(?:\||</t[dh]>\s*<t[dh][^>]*>)?\s*(?:[$€£¥]\s*)?$",
    re.IGNORECASE,
)
RIGHT_ADJACENT_NUM_RE = re.compile(
    r"^\s*(?:\||</t[dh]>\s*<t[dh][^>]*>)?\s*(?P<paren>\(\s*)?(?P<curr>[$€£¥]\s*)?(?P<neg>-)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d{3,})(?:\.\d+)?\s*(?(paren)\))(?![\w.])",
    re.IGNORECASE,
)
PROSE_CONNECTOR_RE = re.compile(
    r"\b(?:was|were|is|of|at|to|from|reached|totaled|reported|posted|recorded|exceeded)\s*$",
    re.IGNORECASE,
)
MONEY_CONTEXT_RE = re.compile(
    r"\$|\busd\b|\bdollars?\b|\b(?:millions|thousands)\b"
    r"|\b(?:revenues?|sales|income|loss(?:es)?|earnings|profits?|eps)\b",
    re.IGNORECASE,
)
PROSE_LOSS_RE = re.compile(
    r"\b(?:net\s+loss|operating\s+loss|gaap\s+loss"
    r"|(?:(?:basic|diluted)\s+)?loss\s+per\s+(?:(?:basic|diluted|common)\s+)*share"
    r"|was\s+a\s+loss)\b"
    r"(?:\s*\([^)\d$€£¥]{0,16}\))?"
    r"(?:\s*[:—–-]|(?P<prose_conn>\s+(?:of|was|were|is|at)\b))?"
    r"(?:\s+(?:usd|us|eur|gbp)\b)?$",
    re.IGNORECASE,
)
PROSE_LOSS_LOOKBACK = 120
MONEY_CONTEXT_CHARS = 200
MONEY_REL_TOL = 0.001
ROUNDED_MIN_SIG_DIGITS = 3
HEADCOUNT_REL_TOL = 0.15


def squad_norm(value: Any) -> str:
    s = unicodedata.normalize("NFKC", str(value if value is not None else "")).lower()
    s = s.translate(PUNCT_TABLE)
    s = ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


cached_squad_norm = lru_cache(maxsize=4096)(squad_norm)

COUNTRY_ALIASES = {squad_norm(k): v for k, v in RAW_COUNTRY_ALIASES.items()}


def country_form_indexes() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    long_forms: dict[str, set[str]] = {}
    short_forms: dict[str, set[str]] = {}
    for surface, canonical in COUNTRY_ALIASES.items():
        if len(surface.replace(" ", "")) <= 3:
            short_forms.setdefault(canonical, set()).add("".join(surface.split()).upper())
        else:
            long_forms.setdefault(canonical, set()).add(surface)
    return long_forms, short_forms


COUNTRY_LONG_FORMS, COUNTRY_SHORT_FORMS = country_form_indexes()


def strip_legal(value: Any) -> str:
    return " ".join(t for t in squad_norm(value).split() if t not in LEGAL_SUFFIXES)


TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def registrable_domain(value: Any) -> str:
    s = unicodedata.normalize("NFKC", str(value if value is not None else "")).strip().lower()
    s = re.sub(r"^[a-z][a-z0-9+.\-]*://", "", s)
    host = s.split("/")[0].split("?")[0].split(":")[0]
    return TLD_EXTRACT(host).top_domain_under_public_suffix or host


def phrase_in(phrase: str, text_norm: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {text_norm} "


def text_years(raw_text: str) -> set[int]:
    return {int(m) for m in YEAR_RE.findall(raw_text)}


def _year_like(match: re.Match) -> bool:
    if any(
        match.group(g)
        for g in (
            "paren_currency",
            "currency",
            "suffix",
            "paren_suffix",
            "sign_before",
            "sign_after",
        )
    ):
        return False
    return YEAR_RE.fullmatch(match.group("number")) is not None


def _rounding_half_unit(number: str, suffix: str) -> float:
    digits = number.replace(",", "")
    if not suffix or len(digits.replace(".", "").lstrip("0")) < ROUNDED_MIN_SIG_DIGITS:
        return 0.0
    decimals = len(digits.partition(".")[2])
    return 0.5 * 10**-decimals * AMOUNT_SCALES[suffix.lower()]


def _loss_prefix(text: str, pos: int) -> re.Match[str] | None:
    prefix = text[max(0, pos - PROSE_LOSS_LOOKBACK) : pos].rstrip()
    return PROSE_LOSS_RE.search(prefix)


def _amounts(raw_text: str, *, skip_year_like: bool) -> Iterator[tuple[float, float]]:
    normalized = SPACE_RUN_RE.sub(" ", raw_text)
    for match in AMOUNT_RE.finditer(normalized):
        if skip_year_like and _year_like(match):
            continue
        suffix = match.group("suffix") or match.group("paren_suffix") or ""
        amount = float(match.group("number").replace(",", ""))
        amount *= AMOUNT_SCALES.get(suffix.lower(), 1.0)
        signed = match.group("sign_before") or match.group("sign_after")
        currency = match.group("paren_currency") or match.group("currency")
        accounting = match.group("paren") and (currency or suffix)
        prose_loss = (
            bool(currency or suffix)
            and amount > 0
            and _loss_prefix(normalized, match.start()) is not None
        )
        if signed or accounting or prose_loss:
            amount = -amount
        yield amount, _rounding_half_unit(match.group("number"), suffix)


def text_amounts(raw_text: str, *, skip_year_like: bool = False) -> list[float]:
    return [amount for amount, _ in _amounts(raw_text, skip_year_like=skip_year_like)]


def parse_amount(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    amounts = text_amounts(str(value or ""))
    return amounts[0] if amounts else None


def _gold_forms(value: Any, aliases: tuple[str, ...]) -> list[Any]:
    return [f for f in [value, *aliases] if f not in (None, "")]


def _short_form_in(form_raw: str, raw_text: str) -> bool:
    pat = rf"(?<![A-Za-z0-9]){re.escape(form_raw)}(?![A-Za-z0-9])"
    return re.search(pat, raw_text) is not None


def _match_person(value: Any, aliases: tuple[str, ...], text_norm: str) -> bool:
    text_tokens = text_norm.split()
    for form in _gold_forms(value, aliases):
        form_norm = squad_norm(form)
        if phrase_in(form_norm, text_norm):
            return True
        name_tokens = form_norm.split()
        if len(name_tokens) < 2:
            continue
        given, surname = name_tokens[0], name_tokens[-1]
        if len(given) < 3:
            continue
        for i, token in enumerate(text_tokens):
            if token != surname:
                continue
            for preceding in text_tokens[max(0, i - 3) : i]:
                if len(preceding) >= 3 and (
                    preceding.startswith(given) or given.startswith(preceding)
                ):
                    return True
    return False


def _item_in_text(item_norm: str, text_norm: str) -> bool:
    if phrase_in(item_norm, text_norm):
        return True
    if " " not in item_norm and len(item_norm) > 3:
        alt = item_norm[:-1] if item_norm.endswith("s") else item_norm + "s"
        return phrase_in(alt, text_norm)
    return False


def _match_entity(value: Any, aliases: tuple[str, ...], text_norm: str) -> bool:
    stripped_text = " ".join(t for t in text_norm.split() if t not in LEGAL_SUFFIXES)
    return any(_item_in_text(strip_legal(f), stripped_text) for f in _gold_forms(value, aliases))


def _match_year(value: Any, aliases: tuple[str, ...], raw_text: str) -> bool:
    golds = set()
    for f in _gold_forms(value, aliases):
        try:
            golds.add(int(f))
        except (TypeError, ValueError):
            continue
    return bool(golds & text_years(raw_text))


GENERIC_COUNTRY_FORMS = frozenset({"state", "states", "union", "republic", "kingdom"})


def _match_country(value: Any, aliases: tuple[str, ...], text_norm: str, raw_text: str) -> bool:
    gold_norm = squad_norm(value)
    canonical = COUNTRY_ALIASES.get(gold_norm, gold_norm)
    long_forms = {canonical, gold_norm} | COUNTRY_LONG_FORMS.get(canonical, set())
    short_forms = set(COUNTRY_SHORT_FORMS.get(canonical, ()))
    for a in aliases:
        norm = squad_norm(a)
        if len(norm.replace(" ", "")) <= 3:
            short_forms.add(str(a).strip())
        elif norm and norm not in GENERIC_COUNTRY_FORMS:
            long_forms.add(norm)
    if any(phrase_in(f, text_norm) for f in long_forms):
        return True
    return any(_short_form_in(f, raw_text) for f in short_forms if f)


def _match_domain(value: Any, aliases: tuple[str, ...], raw_text: str, url: str) -> bool:
    text = raw_text.lower()
    for form in _gold_forms(value, aliases):
        dom = registrable_domain(form)
        if not dom or "." not in dom:
            continue
        if registrable_domain(url) == dom:
            return True
        if re.search(rf"(?<![a-z0-9-]){re.escape(dom)}(?![a-z0-9-])", text):
            return True
    return False


def _match_exact_id(value: Any, aliases: tuple[str, ...], raw_text: str, url: str) -> bool:
    compact = None
    for form in _gold_forms(value, aliases):
        norm = re.sub(r"[\s.\-]", "", str(form)).upper()
        if len(norm) < 2:
            continue
        if len(norm) <= 6:
            if _short_form_in(norm, raw_text):
                return True
        else:
            if compact is None:
                compact = re.sub(r"[^A-Z0-9]", "", f"{raw_text} {url}".upper())
            if norm in compact:
                return True
    return False


def _match_amount(value: Any, aliases: tuple[str, ...], raw_text: str, *, rel_tol: float) -> bool:
    amounts = list(_amounts(raw_text, skip_year_like=True))
    for form in _gold_forms(value, aliases):
        gold = parse_amount(form)
        if gold is None:
            continue
        for amount, half_unit in amounts:
            if gold == 0:
                if abs(amount) < 1:
                    return True
            elif abs(amount - gold) <= max(rel_tol * abs(gold), half_unit):
                return True
    return False


def _adjacent_is_figure(match: re.Match[str] | None) -> bool:
    if match is None:
        return False
    num = match.group("num")
    if (
        "," not in num
        and not match.group("curr")
        and not match.group("paren")
        and not match.group("neg")
        and YEAR_RE.fullmatch(num) is not None
    ):
        return False
    return True


def _has_cell_table_evidence(
    raw_text: str,
    match: re.Match[str],
    line_start: int,
    line_end: int,
    *,
    has_thousands_header: bool,
) -> bool:
    left_window = raw_text[max(line_start, match.start() - 40) : match.start()]
    if PROSE_CONNECTOR_RE.search(left_window.rstrip()) and not has_thousands_header:
        return False
    if has_thousands_header:
        return True
    right_window = raw_text[match.end() : min(line_end, match.end() + 40)]
    if LEFT_CELL_DELIM_RE.search(left_window) or RIGHT_CELL_DELIM_RE.search(right_window):
        return True
    return _adjacent_is_figure(LEFT_ADJACENT_NUM_RE.search(left_window)) or _adjacent_is_figure(
        RIGHT_ADJACENT_NUM_RE.search(right_window)
    )


def _table_amounts(raw_text: str) -> Iterator[float]:
    raw_text = SPACE_RUN_RE.sub(" ", raw_text)
    line_start = 0
    line_end = raw_text.find("\n")
    if line_end == -1:
        line_end = len(raw_text)
    label_scan_pos = 0
    last_count_end = -1
    last_money_end = -1
    thousands_scan_pos = 0
    last_thousands_end = -10_000
    for match in TABLE_FIGURE_RE.finditer(raw_text):
        paren_currency, paren_open, currency, minus, digits, decimals, paren_close, unit = (
            match.groups()
        )
        currency = (paren_currency or "").strip() or currency
        figure = float(digits.replace(",", "") + (decimals or ""))
        if figure < 1:
            continue
        while match.start() > line_end:
            line_start = line_end + 1
            line_end = raw_text.find("\n", line_start)
            if line_end == -1:
                line_end = len(raw_text)
            label_scan_pos = line_start
            last_count_end = -1
            last_money_end = -1
        year_like = "," not in digits and not decimals and 1900 <= figure <= 2100
        money_context = MONEY_CONTEXT_RE.search(
            raw_text, max(0, match.start() - MONEY_CONTEXT_CHARS), match.end()
        )
        explicit_neg = bool(minus or (paren_open and paren_close))
        loss_match = _loss_prefix(raw_text, match.start()) if (unit or currency) else None
        prose_loss = loss_match is not None
        prose_connected = loss_match is not None and loss_match.group("prose_conn") is not None
        if unit:
            scales: tuple[float, ...] = (AMOUNT_SCALES[unit.lower()],)
        elif prose_connected:
            scales = (1.0,)
        elif money_context and figure < 1e6 and not year_like:
            scales = (1.0, 1e3, 1e6)
        elif (
            money_context
            and 1e6 <= figure < 1e9
            and not TABLE_COUNT_NOUN_RE.match(raw_text, match.end())
        ):
            if label_scan_pos < match.start():
                for m in TABLE_COUNT_LABEL_RE.finditer(raw_text, label_scan_pos, match.start()):
                    last_count_end = m.end()
                for m in MONEY_LINE_ITEM_RE.finditer(raw_text, label_scan_pos, match.start()):
                    last_money_end = m.end()
                label_scan_pos = match.end()
            if thousands_scan_pos < match.start():
                for m in THOUSANDS_HEADER_RE.finditer(raw_text, thousands_scan_pos, match.start()):
                    last_thousands_end = m.end()
                thousands_scan_pos = match.start()
            has_thousands_header = match.start() - last_thousands_end <= 1000
            if last_count_end <= last_money_end and _has_cell_table_evidence(
                raw_text,
                match,
                line_start,
                line_end,
                has_thousands_header=has_thousands_header,
            ):
                scales = (1.0, 1e3)
            else:
                scales = (1.0,)
        else:
            scales = (1.0,)
        sign = -1.0 if explicit_neg or prose_loss else 1.0
        yield from (sign * figure * scale for scale in scales)


def _match_table_figure(value: Any, raw_text: str, *, rel_tol: float) -> bool:
    gold = parse_amount(value)
    if not gold:
        return False
    return any(abs(amount - gold) / abs(gold) <= rel_tol for amount in _table_amounts(raw_text))


Cue = str | tuple[str, ...]


def _cue_in(cue: Cue, text_norm: str) -> bool:
    phrases = (cue,) if isinstance(cue, str) else cue
    return all(phrase_in(cached_squad_norm(p), text_norm) for p in phrases)


FIELD_TYPES = frozenset(
    {"person", "entity", "year", "country", "domain", "exact_id", "money", "numeric_band"}
)


def gold_in_text(
    field_type: str,
    value: Any,
    aliases: tuple[str, ...] = (),
    *,
    text: str,
    url: str = "",
    cues: tuple[Cue, ...] = (),
) -> bool:
    raw = text or ""
    norm = squad_norm(raw)
    if cues and not any(_cue_in(c, norm) for c in cues):
        return False
    if field_type == "person":
        return _match_person(value, aliases, norm)
    if field_type == "entity":
        return _match_entity(value, aliases, norm)
    if field_type == "year":
        return _match_year(value, aliases, raw)
    if field_type == "country":
        return _match_country(value, aliases, norm, raw)
    if field_type == "domain":
        return _match_domain(value, aliases, raw, url)
    if field_type == "exact_id":
        return _match_exact_id(value, aliases, raw, url)
    if field_type == "money":
        return _match_amount(value, aliases, raw, rel_tol=MONEY_REL_TOL) or _match_table_figure(
            value, raw, rel_tol=MONEY_REL_TOL
        )
    if field_type == "numeric_band":
        return _match_amount(value, aliases, raw, rel_tol=HEADCOUNT_REL_TOL)
    raise ValueError(f"unknown field_type {field_type!r}")
