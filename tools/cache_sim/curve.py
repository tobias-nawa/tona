# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""python3 tools/cache_sim/curve.py --slots 12,40,70,99,139 trace.txt

The miss curve of a model (engine/models/qwen35moe/miss_curve_data.h): the share of the distinct experts a layer needs
in a pass that are not in the layer's LRU cache with the given number of slots, replayed on one routing trace. The
router and the prompts decide it, not the card, so one trace gives every slot count. The trace is a TONA_ROUTE_TRACE
text file of the CUDA engine (record with TONA_PREFETCH=0) or a TONA_ROUTE_TRACE_P file of the HIP engine (--binary,
with --experts and --used). The engine starts every layer with the most picked experts of the model's profile
(core/experts/slot_seed.h), so the replay starts each layer with the experts the trace picks most often (the trace
stands in for the profile) and counts every pass. Without that seed the replay misses 1.5 to 2.2 times as often as the
engine's own counters on the same trace (Ornith 0.052 against 0.033, Bolt 0.117 against 0.053); with it 1.15 and 1.25
times (research/measurements/2026-12-24-miss-curve.md)."""

import argparse
from collections import Counter

from policies import LruCache
from route_trace import load_passes, read_text_trace, set_experts, set_used, text_trace_counts


def decode_only(passes, max_tokens: int):
    """The passes that carry at most `max_tokens` tokens in every layer: decode and the verify pass of the MTP head (the
    engine's narrow pass is 8 tokens wide), not the prefill chunks."""
    return [ps for ps in passes if all(lp.ntok <= max_tokens for lp in ps)]


def seeded_miss_share(passes, slots: int) -> float:
    """Miss share of the experts a layer needs per pass with an LRU cache of `slots` per layer that starts with the
    layer's `slots` most picked experts of the trace."""
    n_layer = 1 + max(lp.layer for ps in passes for lp in ps)
    freq = [Counter() for _ in range(n_layer)]
    for ps in passes:
        for lp in ps:
            freq[lp.layer].update(lp.union)
    caches = [LruCache(slots) for _ in range(n_layer)]
    for cache, count in zip(caches, freq, strict=True):
        for e, _ in reversed(count.most_common(slots)):
            cache.order[e] = 1
    hits = total = 0
    for ps in passes:
        for lp in ps:
            cache = caches[lp.layer]
            total += len(lp.union)
            hits += sum(e in cache for e in lp.union)
            cache.demand(lp.union, lp.ntok, None)
    return 1.0 - hits / max(total, 1)


def curve(passes, slots_list) -> list[tuple[int, float]]:
    """(slots, miss share) for each slot count."""
    return [(n, seeded_miss_share(passes, n)) for n in slots_list]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--slots", required=True, help="comma separated slots per layer")
    ap.add_argument("--binary", action="store_true", help="TONA_ROUTE_TRACE_P (logits) instead of the text trace")
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--used", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=8, help="passes wider than this are prefill and are dropped")
    args = ap.parse_args(argv)
    slots = [int(x) for x in args.slots.split(",")]
    if args.binary:
        set_experts(args.experts)
        set_used(args.used)
        passes = load_passes(args.trace)
    else:
        passes = read_text_trace(args.trace)
        hits, misses = text_trace_counts(args.trace)
        print(f"recorded by the engine: {misses / max(1, hits + misses):.4f} miss share over {hits + misses} unions")
    passes = decode_only(passes, args.max_tokens)
    print(f"{len(passes)} decode passes")
    for n, rate in curve(passes, slots):
        print(f"slots {n:4d}  miss share {rate:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
