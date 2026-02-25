from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

K1 = 1.2
B = 0.75


@dataclass(frozen=True)
class Passage:
    counts: dict[str, int]
    length: int


def passage(counts: Counter[str]) -> Passage:
    return Passage(dict(counts), sum(counts.values()))


def scores(query_terms: set[str], passages: list[Passage]) -> list[float]:
    total = len(passages)
    if total == 0:
        return []
    average_length = sum(p.length for p in passages) / total or 1.0

    document_frequency = Counter()
    for p in passages:
        for term in query_terms:
            if term in p.counts:
                document_frequency[term] += 1

    idf = {
        term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }

    out = []
    for p in passages:
        norm = K1 * (1 - B + B * p.length / average_length)
        score = 0.0
        for term, weight in idf.items():
            frequency = p.counts.get(term)
            if frequency:
                score += weight * frequency * (K1 + 1) / (frequency + norm)
        out.append(score)
    return out
