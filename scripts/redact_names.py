import json
import os
import re
import sys
from pathlib import Path

from needle.shared.io import load_jsonl, write_json, write_jsonl

REDACTED = "[redacted]"
GAP = r"(?:%[0-9a-f]{2}|[\W_])*"


def _whole(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![^\W\d_])(?:{pattern})(?![^\W\d_])", re.IGNORECASE)


class Person:
    def __init__(self, line: str) -> None:
        name, *aliases = filter(None, (re.findall(r"[^\W_]+", form) for form in line.split("|")))
        forms = [name, [name[-1], *name[:-1]], *aliases]
        self.forms = _whole("|".join(GAP.join(map(re.escape, form)) for form in forms))
        parts = "|".join(re.escape(part) for part in sorted(name, key=len, reverse=True))
        self.parts = re.compile(parts, re.IGNORECASE)
        self.lone_parts = _whole(parts)

    def named_in(self, text: str) -> bool:
        return self.forms.search(text) is not None

    def initials(self, text: str) -> str:
        text = self.forms.sub(lambda m: self.parts.sub(lambda p: p[0][0], m[0]), text)
        return self.lone_parts.sub(lambda m: m[0][0], text)


def _redact_text(text: str, people: list[Person], known: list[Person]) -> str:
    if text.startswith("{"):
        try:
            nested = json.loads(text)
        except ValueError:
            pass
        else:
            clean = redact(nested, people, known)
            return text if clean == nested else json.dumps(clean, sort_keys=True)
    for person in people:
        if person in known or person.named_in(text):
            text = person.initials(text)
    return text


def redact(node, people: list[Person], known: list[Person] | None = None):
    known = known or []
    if isinstance(node, dict):
        if "snippet" in node:
            text = "\n".join(str(value) for value in node.values())
            known = [person for person in people if person.named_in(text)]
            if known:
                node = {**node, "snippet": REDACTED}
        return {key: redact(value, people, known) for key, value in node.items()}
    if isinstance(node, list):
        return [redact(value, people, known) for value in node]
    if isinstance(node, str):
        return _redact_text(node, people, known)
    return node


def main(paths: list[str]) -> None:
    people = [Person(ln) for ln in os.environ.get("REDACT_NAMES", "").splitlines() if ln.strip()]
    if not people:
        print("::warning::REDACT_NAMES is empty, publishing without redaction")
        return
    for path in paths:
        jsonl = path.endswith(".jsonl")
        data = load_jsonl(path) if jsonl else json.loads(Path(path).read_text(encoding="utf-8"))
        clean = redact(data, people)
        if clean != data:
            (write_jsonl if jsonl else write_json)(clean, path)


if __name__ == "__main__":
    main(sys.argv[1:])
