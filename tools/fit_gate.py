#!/usr/bin/env python3
"""Fits the learned gate of the expert prefetch (engine/backend/cuda/gate_sidecar.h) for one model.

    1. Run tona-server with TONA_FEAT_DUMP=<dump file> (CUDA backend, an offloaded MoE model, prefetch off or on).
    2. python3 tools/fit_gate.py collect --port 8662 --prose text.txt --code <source dir>   (sends mixed requests)
    3. Stop the server, then: python3 tools/fit_gate.py fit <dump file> --out <model.gguf>.gate

The dump holds, per layer pass, the router input x_l, the true router logits of layer l and the stale-gate logits of
layer l + 1. The fit is a ridge regression of (true logits of l + 1 - stale logits) on x_l, cut to rank r by projecting
onto the main directions of its fitted values (reduced-rank regression). `fit` reports the recall of the true top-10
experts of the next layer by the top-8 candidates per token on held-out passes, for the stale gate and with the
correction. Needs numpy (tools/tests/requirements.txt); 20 s of CPU for 30 000 tokens and 46 layers.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DUMP_MAGIC = b"TGDUMP01"
GATE_MAGIC = b"TGATE001"
TOP_USED = 10  # experts a token routes to
CANDIDATES = 8  # candidates per token the prefetch looks at first
HELD_OUT = 0.2
RIDGE = 1e-3  # relative to the mean diagonal of x^T x: keeps the solve stable when the inputs are correlated


def numpy():
    try:
        import numpy as np
    except ImportError:
        sys.exit("fit_gate.py needs numpy: pip install --require-hashes -r tools/tests/requirements.txt")
    return np


@dataclass
class Dump:
    path: Path
    model_hash: int
    d: int
    n_expert: int
    n_layer: int
    passes: list  # per pass: list of (offset, layer, tokens), layers 0 .. n_layer - 2 in order


def read_dump(path: Path) -> Dump:
    np = numpy()
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(raw[:8]) != DUMP_MAGIC:
        sys.exit(f"{path} is not a gate dump")
    model_hash = struct.unpack("<Q", bytes(raw[8:16]))[0]
    d, n_expert, n_layer = struct.unpack("<III", bytes(raw[16:28]))
    pos, passes, cur = 28, [], []
    while pos + 8 <= raw.shape[0]:
        layer, nb = struct.unpack("<ii", bytes(raw[pos : pos + 8]))
        size = 2 * nb * (d + 2 * n_expert)
        if pos + 8 + size > raw.shape[0]:
            break
        if cur and layer <= cur[-1][1]:
            passes.append(cur)
            cur = []
        cur.append((pos, layer, nb))
        pos += 8 + size
    passes.append(cur)
    whole = [p for p in passes if [r[1] for r in p] == list(range(len(p))) and len(p) == n_layer - 1]
    return Dump(path, model_hash, d, n_expert, n_layer, whole)


def record(dump: Dump, rec):
    """x, true logits of the layer, stale logits of the next layer of one record, as float32"""
    np = numpy()
    pos, _, nb = rec
    d, e = dump.d, dump.n_expert
    raw = np.memmap(dump.path, dtype=np.float16, mode="r", offset=pos + 8, shape=(nb * (d + 2 * e),))
    x = raw[: nb * d].reshape(nb, d).astype(np.float32)
    t = raw[nb * d : nb * (d + e)].reshape(nb, e).astype(np.float32)
    s = raw[nb * (d + e) :].reshape(nb, e).astype(np.float32)
    return x, t, s


def layer_rows(dump: Dump, layer: int, passes: list):
    """x_l and the residual (true logits of l + 1 - stale logits) of the passes, stacked over the tokens"""
    np = numpy()
    xs, rs = [], []
    for p in passes:
        x, _, s = record(dump, p[layer])
        _, t_next, _ = record(dump, p[layer + 1])
        xs.append(x)
        rs.append(t_next - s)
    return np.concatenate(xs), np.concatenate(rs)


def fit_layer(x, resid, rank: int):
    """A (rank x d) and B (n_expert x rank) with correction = B (A x)"""
    np = numpy()
    gram = x.T @ x
    lam = RIDGE * np.trace(gram) / x.shape[1]
    ridge = np.linalg.solve(gram + lam * np.eye(x.shape[1], dtype=np.float32), x.T @ resid)
    _, _, vt = np.linalg.svd(x @ ridge, full_matrices=False)
    top = vt[:rank]
    return (ridge @ top.T).T.astype(np.float16), top.T.astype(np.float16)


def top_set(logits, k: int):
    np = numpy()
    return set(np.argpartition(-logits, k, axis=1)[:, :k].ravel().tolist())


def recall(dump: Dump, passes: list, mats: dict) -> tuple[float, float]:
    """Recall of the true top-10 of layer l + 1 by the top-8 candidates per token: stale gate, corrected gate"""
    np = numpy()
    hit = {"stale": 0, "learned": 0}
    total = 0
    for layer, (a, b) in mats.items():
        for p in passes:
            x, _, s = record(dump, p[layer])
            _, t_next, _ = record(dump, p[layer + 1])
            truth = top_set(t_next, TOP_USED)
            total += len(truth)
            hit["stale"] += len(top_set(s, CANDIDATES) & truth)
            learned = s + (x @ a.astype(np.float32).T) @ b.astype(np.float32).T
            hit["learned"] += len(top_set(learned, CANDIDATES) & truth)
    return 100.0 * hit["stale"] / total, 100.0 * hit["learned"] / total


def write_gate(path: Path, dump: Dump, rank: int, mats: dict) -> None:
    np = numpy()
    n_pairs = dump.n_layer - 1
    with open(path, "wb") as fh:
        fh.write(GATE_MAGIC)
        fh.write(struct.pack("<IIII", rank, dump.d, dump.n_expert, n_pairs))
        fh.write(struct.pack("<Q", dump.model_hash))
        for layer in range(n_pairs):
            fh.write(np.ascontiguousarray(mats[layer][0]).tobytes())
        for layer in range(n_pairs):
            fh.write(np.ascontiguousarray(mats[layer][1]).tobytes())


def zero_pair(dump: Dump, rank: int):
    """The last pair has no true logits to learn from (the dump has none for the last layer): no correction"""
    np = numpy()
    return np.zeros((rank, dump.d), np.float16), np.zeros((dump.n_expert, rank), np.float16)


def cmd_fit(args) -> None:
    dump = read_dump(Path(args.dump))
    n_train = int((1.0 - HELD_OUT) * len(dump.passes))
    print(f"d {dump.d}, experts {dump.n_expert}, layers {dump.n_layer}, passes {len(dump.passes)}")
    if n_train < 1 or n_train == len(dump.passes):
        sys.exit("too few passes in the dump")
    pairs = range(dump.n_layer - 2)  # (l, l + 1) with a record of both layers
    held = {}
    for layer in pairs:
        x, resid = layer_rows(dump, layer, dump.passes[:n_train])
        held[layer] = fit_layer(x, resid, args.rank)
    stale, learned = recall(dump, dump.passes[n_train:], {layer: held[layer] for layer in pairs[:: args.stride]})
    print(
        f"held-out recall of the true top-{TOP_USED} by the top-{CANDIDATES} candidates: stale {stale:.1f} %, "
        f"rank {args.rank} {learned:.1f} %"
    )
    mats = {layer: fit_layer(*layer_rows(dump, layer, dump.passes), args.rank) for layer in pairs}
    mats[dump.n_layer - 2] = zero_pair(dump, args.rank)
    write_gate(Path(args.out), dump, args.rank, mats)
    print(f"wrote {args.out}")


def prompts(prose: str, code_files: list[str], n: int, seed: int = 7):
    rng = random.Random(seed)
    for i in range(n):
        if i % 2 == 0:
            o = rng.randrange(0, max(1, len(prose) - 700))
            yield "Continue the following text in the same style:\n\n" + prose[o : o + 450]
        else:
            t = rng.choice(code_files)
            o = rng.randrange(0, max(1, len(t) - 500))
            yield "Explain what this code does and how to improve it:\n\n" + t[o : o + 450]


def cmd_collect(args) -> None:
    prose = Path(args.prose).read_text(encoding="utf-8", errors="ignore")
    suffixes = {".cpp", ".h", ".cu", ".py", ".rs"}
    paths = [p for p in sorted(Path(args.code).rglob("*")) if p.suffix in suffixes]
    files = [t for t in (p.read_text(encoding="utf-8", errors="ignore") for p in paths) if len(t) > 1500]
    if not files or len(prose) < 2000:
        sys.exit("need a prose file of at least 2000 characters and source files of at least 1500")
    for i, text in enumerate(prompts(prose, files, args.requests)):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 200, "temperature": 0.7, "seed": i}
        url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            json.load(resp)
        print(f"request {i + 1}/{args.requests}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="send mixed requests to a running tona-server that writes the dump")
    c.add_argument("--port", type=int, default=8662)
    c.add_argument("--prose", required=True, help="a text file (prose), at least 2000 characters")
    c.add_argument("--code", required=True, help="a directory with source files")
    c.add_argument("--requests", type=int, default=130, help="200 tokens each; 130 give about 30 000 tokens")
    c.set_defaults(fn=cmd_collect)
    f = sub.add_parser("fit", help="fit the correction and write the sidecar file")
    f.add_argument("dump")
    f.add_argument("--out", required=True, help="<model.gguf>.gate, next to the first GGUF file")
    f.add_argument("--rank", type=int, default=64)
    f.add_argument("--stride", type=int, default=5, help="layers whose held-out recall is reported (every n-th)")
    f.set_defaults(fn=cmd_fit)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
