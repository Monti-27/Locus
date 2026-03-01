from __future__ import annotations

import random
from dataclasses import dataclass

CUTOFFS = (1, 5, 10)
RESAMPLES = 2000
SEED = 20261215


@dataclass(frozen=True)
class Outcome:
    task_id: str
    gold_ranks: list[int | None]

    def hit(self, k: int) -> float:
        return float(any(rank is not None and rank <= k for rank in self.gold_ranks))

    def recall(self, k: int) -> float:
        found = sum(rank is not None and rank <= k for rank in self.gold_ranks)
        return found / len(self.gold_ranks)

    def reciprocal_rank(self) -> float:
        ranks = [rank for rank in self.gold_ranks if rank is not None]
        return 1 / min(ranks) if ranks else 0.0


def measures(outcome: Outcome) -> dict[str, float]:
    row = {"mrr": outcome.reciprocal_rank()}
    for k in CUTOFFS:
        row[f"hit@{k}"] = outcome.hit(k)
        row[f"recall@{k}"] = outcome.recall(k)
    return row


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def interval(values: list[float], level: float = 0.95) -> tuple[float, float]:
    rng = random.Random(SEED)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(RESAMPLES))
    tail = (1 - level) / 2
    return means[int(tail * RESAMPLES)], means[int((1 - tail) * RESAMPLES) - 1]


def paired_difference(ours: list[float], theirs: list[float]) -> tuple[float, tuple[float, float], float]:
    deltas = [a - b for a, b in zip(ours, theirs, strict=True)]
    observed = mean(deltas)
    rng = random.Random(SEED)
    n = len(deltas)
    resampled = sorted(mean(rng.choices(deltas, k=n)) for _ in range(RESAMPLES))
    low, high = resampled[int(0.025 * RESAMPLES)], resampled[int(0.975 * RESAMPLES) - 1]
    flipped = sum((delta <= 0) if observed > 0 else (delta >= 0) for delta in resampled) / RESAMPLES
    return observed, (low, high), flipped
