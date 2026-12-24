# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The sparse layers of Bienenelfe for tools/reference_impls/kolibri1.py: NVFP4 rounding, the two-stage key selection
and the attention over the selected keys. Standard library only; the sources of each rule are in the docstring of
kolibri1.py."""

import math

SINKS, RECENT = 8, 128  # sparse_layout.py: 8 sinks when the index compression is not 1; index_num_local_tokens = 128


def e4m3(v: float) -> float:
    """Nearest E4M3 value (3 mantissa bits, 448 at most, 2^-9 the smallest), ties to even."""
    if v <= 0:
        return 0.0
    v = min(v, 448.0)
    e = max(math.floor(math.log2(v)), -6)
    step = 2.0 ** (e - 3)
    return min(round(v / step) * step, 448.0)  # Python's round() is ties to even


def nvfp4(x: list[float]) -> list[float]:
    """Groups of 16: scale E4M3(amax / 6), elements on the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even."""
    out = []
    for g in range(0, len(x), 16):
        grp = x[g : g + 16]
        scale = e4m3(max(abs(v) for v in grp) / 6.0)
        if scale == 0.0:
            out += [0.0] * len(grp)
            continue
        for v in grp:
            a = min(abs(v) / scale, 6.0)
            step = 0.5 if a < 2.0 else 1.0 if a < 4.0 else 2.0
            out.append(math.copysign(round(a / step) * step, v) * scale)
    return out


def score(q_route: list[list[float]], key: list[float], hd: int) -> float:
    total = 0.0
    for q in q_route:
        total += max(sum(map(float.__mul__, q, key)), 0.0)
    return total / (len(q_route) * math.sqrt(hd))


def top_k(scores: dict[int, float] | list[float], k: int) -> list[int]:
    items = scores.items() if isinstance(scores, dict) else enumerate(scores)
    return sorted((i for i, v in items if v > -math.inf), key=lambda i: (-scores[i], i))[:k]


def stage_one(q_route, keys0, n: int, pool_block: int, pool_blocks: int, hd: int) -> list[bool]:
    """The pool: every key up to pool_blocks * pool_block, else the keys of the best blocks of NVFP4 means."""
    if n <= pool_blocks * pool_block:
        return [True] * n
    n_full = n // pool_block
    sc = []
    for b in range(n_full):
        rows = keys0[b * pool_block : (b + 1) * pool_block]
        mean = nvfp4([sum(r[i] for r in rows) / pool_block for i in range(hd)])
        sc.append(score(q_route, mean, hd))
    sc.append(0.0 if n % pool_block else -math.inf)  # the open block competes with 0
    chosen = set(top_k(sc, pool_blocks))
    return [(j // pool_block) in chosen for j in range(n)]


def select(q_route, keys0, n: int, pool: list[bool], index_topk: int, hd: int) -> list[int]:
    """The keys a query attends to: all while n is small, else sinks, recent keys and the best of the pool."""
    if n <= index_topk + SINKS + RECENT:
        return list(range(n))
    sc = {j: score(q_route, nvfp4(keys0[j]), hd) for j in range(SINKS, n - RECENT) if pool[j]}
    return sorted(set(range(SINKS)) | set(range(n - RECENT, n)) | set(top_k(sc, index_topk)))


def attend(q: list[float], keys, vals, cells: list[int], heads: tuple[int, int, int]) -> list[float]:
    """Softmax attention of every head over the cells; K and V are the NVFP4 cache."""
    n_head, n_kv, hd = heads
    group, ctx = n_head // n_kv, []
    for hh in range(n_head):
        g, qh = hh // group, q[hh * hd : (hh + 1) * hd]
        s = [sum(map(float.__mul__, qh, keys[j][g * hd : (g + 1) * hd])) / math.sqrt(hd) for j in cells]
        top = max(s)
        e = [math.exp(a - top) for a in s]
        z = sum(e)
        ctx += [sum(e[t] / z * vals[cells[t]][g * hd + i] for t in range(len(cells))) for i in range(hd)]
    return ctx
