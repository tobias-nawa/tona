# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Intervals, the paired exact test and the sample size of the needle test (standard library only)."""

import math
from statistics import NormalDist


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of k hits in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p of b versus c discordant pairs under p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_diff(b: int, c: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Difference (second minus first) with a Wald interval from the discordant pairs: b = first right and second
    wrong, c = the opposite, n = all pairs. Var(d) = (b + c - (b - c)^2 / n) / n^2."""
    if n == 0:
        return 0.0, 0.0, 0.0
    d = (c - b) / n
    half = z * math.sqrt(max(0.0, b + c - (b - c) ** 2 / n)) / n
    return d, d - half, d + half


def pairs_needed(psi: float, d: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Pairs for McNemar to find a difference d when a fraction psi of the pairs is discordant (Connor 1987):
    n = (z_a sqrt(psi) + z_b sqrt(psi - d^2))^2 / d^2."""
    nd = NormalDist()
    za, zb = nd.inv_cdf(1 - alpha / 2), nd.inv_cdf(power)
    return math.ceil((za * math.sqrt(psi) + zb * math.sqrt(max(0.0, psi - d * d))) ** 2 / (d * d))


def detectable(psi: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest difference that n pairs resolve at the given discordance (inverse of pairs_needed, by bisection)."""
    lo, hi = 1e-4, min(1.0, psi)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pairs_needed(psi, mid, alpha, power) > n else (lo, mid)
    return hi


# Two-sided 97.5 % points of Student's t by degrees of freedom (standard tables); 1.96 beyond the table.
T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042,
}  # fmt: skip


def t_crit(df: int) -> float:
    """t value for df degrees of freedom; the next lower tabulated df above 20 (conservative)."""
    if df < 1:
        return float("inf")
    if df > 30:
        return 1.96
    return T975[max(k for k in T975 if k <= df)]


def text_spread(rates: list[float]) -> tuple[float, float, float, float]:
    """Mean, standard deviation and t interval over per-text rates. The needles of one text share a document, so the
    texts are the independent units; with one text there is no spread and the interval is (0, 1)."""
    n = len(rates)
    mean = sum(rates) / n if n else 0.0
    if n < 2:
        return mean, 0.0, 0.0, 1.0
    sd = math.sqrt(sum((r - mean) ** 2 for r in rates) / (n - 1))
    half = t_crit(n - 1) * sd / math.sqrt(n)
    return mean, sd, max(0.0, mean - half), min(1.0, mean + half)


def texts_needed(sd_diff: float, d: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Texts for a paired t test to find a difference d in the text rates when the per-text differences have the
    standard deviation sd_diff: n = ((z_a + z_b) sd / d)^2, plus 1 for the t instead of the normal quantile."""
    nd = NormalDist()
    z = nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)
    return math.ceil((z * sd_diff / d) ** 2) + 1
