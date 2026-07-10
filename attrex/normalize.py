"""Text normalization."""

import re

_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    # Lowercase, turn hyphens/slashes into spaces, drop punctuation, collapse
    # whitespace. Hyphen handling makes "a-line" and "a line" match.
    text = text.lower().replace("-", " ").replace("/", " ")
    text = _NON_ALNUM.sub(" ", text)
    return _WS.sub(" ", text).strip()
