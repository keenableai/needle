import re
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "paper" / "needle.tex"


def test_main_text_never_refers_to_the_appendix():
    text = re.sub(r"(?<!\\)%.*", "", TEX.read_text())
    main, appendix = text.split("\\begin{document}", 1)[1].split("\\appendix", 1)
    labels = set(re.findall(r"\\label\{([^}]+)\}", appendix))
    refs = {r for group in re.findall(r"\\\w*ref\*?\{([^}]+)\}", main) for r in group.split(",")}
    assert not refs & labels, sorted(refs & labels)
    assert not re.search(r"appendi(x|ces)", main, re.IGNORECASE)
