import json
import os
import re
import sys
from collections.abc import Iterator
from typing import Any
from unicodedata import normalize
from urllib.parse import unquote

REDACTED = "[redacted]"


def _plain(text: str) -> str:
    return normalize("NFKC", unquote(text)).casefold()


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
            if not key.isidentifier():
                yield _plain(key)
            yield from _texts(value)
    elif isinstance(node, list | tuple):
        for value in node:
            yield from _texts(value)
    elif isinstance(node, str):
        if node.lstrip().startswith(("{", "[")):
            try:
                nested = json.loads(node)
            except ValueError:
                pass
            else:
                yield from _texts(nested)
                return
        yield _plain(node)


def _named(node: Any, listed: re.Pattern[str]) -> bool:
    return any(map(listed.search, _texts(node)))


def _redact(node: Any, listed: re.Pattern[str]) -> Any:
    if isinstance(node, dict):
        if "snippet" in node and _named(node, listed):
            blank = {key: "" for key in ("url", "snippet", "reasoning") if key in node}
            node = {**node, **blank, "title": REDACTED}
        return {key: _redact(value, listed) for key, value in node.items()}
    if isinstance(node, list):
        return [_redact(value, listed) for value in node]
    return REDACTED if isinstance(node, str) and _named(node, listed) else node


def drop_listed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    listed = _listed()
    return [row for row in rows if not _named(row, listed)] if listed else rows


def redact_report(report: dict[str, Any]) -> dict[str, Any]:
    listed = _listed()
    if listed is None:
        print("::warning::REDACT_NAMES lists no names, publishing as is", file=sys.stderr)
        return report
    return _redact(report, listed)
