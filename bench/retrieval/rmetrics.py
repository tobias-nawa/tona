# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Metrics of the retrieval yardstick: file-level ranking, hit@k, MRR, nDCG, paired bootstrap."""

import math
import random


def first_rank(ranking: list[str], answers: set[str]) -> int | None:
    """1-based rank of the first answer in the ranking, None if absent."""
    for i, path in enumerate(ranking, start=1):
        if path in answers:
            return i
    return None


def per_query(ranking: list[str], answers: set[str]) -> dict[str, float]:
    rank = first_rank(ranking, answers)
    gains = [1.0 if p in answers else 0.0 for p in ranking[:10]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(answers), 10)))
    return {
        "hit5": float(rank is not None and rank <= 5),
        "hit10": float(rank is not None and rank <= 10),
        "mrr10": 1.0 / rank if rank is not None and rank <= 10 else 0.0,
        "ndcg10": dcg / ideal if ideal else 0.0,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def paired_bootstrap(a: list[float], b: list[float], rounds: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """Mean of b - a with a 95 % percentile interval over queries (the same queries in both arms)."""
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    if not diffs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return mean(diffs), means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def discordant(a: list[float], b: list[float]) -> tuple[int, int]:
    """(only a hit, only b hit): the counts a paired test on binary outcomes rests on."""
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x > y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y > x)
    return only_a, only_b


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]
