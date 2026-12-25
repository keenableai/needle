import json
import os
import re
from collections.abc import Iterator
from typing import Any
from unicodedata import normalize
from urllib.parse import unquote

REDACTED = "[redacted]"


def _plain(text: str) -> str:
    return normalize("NFKC", unquote(text))


def _listed() -> re.Pattern[str] | None:
    patterns = []
    for line in _plain(os.environ.get("REDACT_NAMES", "")).splitlines():
        name, *aliases = line.split("|")
        *given, surname = name.split() or [""]
        for form in (name, " ".join([surname, *given]), *aliases):
            if words := re.findall(r"[^\W_]+", form):
                patterns.append(r"[\W_]*".join(words))
    if not patterns:
        return None
    return re.compile(rf"(?<![^\W\d_])(?:{'|'.join(patterns)})(?![^\W\d_])", re.IGNORECASE)


def _texts(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _texts(key)
            yield from _texts(value)
    elif isinstance(node, list | tuple):
        for value in node:
            yield from _texts(value)
    elif isinstance(node, str):
        if node.startswith(("{", "[")):
            try:
                nested = json.loads(node)
            except ValueError:
                pass
            else:
                yield from _texts(nested)
                return
        yield _plain(node)


def drop_listed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    listed = _listed()
    if listed is None:
        return rows
    return [row for row in rows if not any(map(listed.search, _texts(row)))]


def _blank(result: dict[str, Any]) -> dict[str, Any]:
    blank = {**result, "title": REDACTED, "url": "", "snippet": ""}
    if "reasoning" in result:
        blank["reasoning"] = None
    return blank


def redact_results(report: dict[str, Any]) -> dict[str, Any]:
    listed = _listed()
    if listed is None:
        return report
    engines = {}
    for name, engine in report["engines"].items():
        per_query = [
            {
                **pq,
                "results": [
                    _blank(r) if any(map(listed.search, _texts(r))) else r for r in pq["results"]
                ],
            }
            for pq in engine["per_query"]
        ]
        engines[name] = {**engine, "per_query": per_query}
    return {**report, "engines": engines}
