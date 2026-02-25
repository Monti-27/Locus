from __future__ import annotations

import re
from collections import Counter

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
MAX_TOKEN_CHARS = 40


def tokens(text: str) -> list[str]:
    out = []
    for word in WORD.findall(text):
        if len(word) > MAX_TOKEN_CHARS:
            continue
        whole = word.lower()
        parts = [part.lower() for part in PART.findall(word)]
        out.extend(parts)
        if len(parts) > 1:
            out.append(whole)
    return out


def term_counts(text: str) -> Counter[str]:
    return Counter(tokens(text))
