#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Bienenelfe (GGUF architecture kolibri1) in double precision, standard library only.

Written from the publisher's model card (Aleph Alpha, Bienenelfe 1.1), the sizes and flags stored in the GGUF
(`kolibri1.*` keys), and the publisher's serving code (aleph-alpha-inference at 31f8bd12, cited below). It shares no
  code
with the engine.

Window layers (all layers before the first sparse one, and every window layer after it): grouped-query attention over
  the
last `sliding_window` positions including the current one, q and k RMSNorm per head, NeoX rotary pairs, softmax scale
head_dim^-0.5 (bienenelfe1.py `self.scaling = self.head_dim**-0.5`), sandwich norms (post_attn_norm and post_ffn_norm
before the residual add), the dense feed-forward of the leading layers, the sigmoid router (top-k over logit + bias,
  ties
to the lower index, weights are the unbiased sigmoid of the chosen logits, not normalized: routing.py) and the ungated
shared expert.

Sparse layers (`--full`), as far as the serving code defines them:
  - no RoPE and no window (bienenelfe1.py: `if is_full_attention: self.rotary_emb = None`); q and k are normalized per
    head before the attention call, so the routing keys are the normalized K of KV head 0;
  - the routing queries are the first 12 query heads (vllm_backend.py `route_q`, `GROUP_HEADS = 12`: the first KV group
    of the model, 48 heads / 4 KV heads; the mini has 12 heads, so all of them), the
    routing keys the keys of KV head 0 (summary_cache.py: "route_k ... the keys of the model's KV head 0");
  - score = head_dim^-0.5 / n_route * sum over the routing heads of ReLU(q . k) (summary_scan.py `weight`; the factor
    does not change a ranking);
  - up to `pool_blocks * pool_block` keys (index_pool_size, 16,384 in the model) the pool is every key and a query
    scores
    token by token ("Such a row's source pool is the identity over its context"); beyond that each block of
    `pool_block` keys is summarized by the NVFP4 mean of its routing keys (summary_cache.py: "the NVFP4 mean of the
    routing keys", the FP32 sum of the open block is kept as `partial`, so the mean is taken before the rounding), the
    best `pool_blocks` blocks (a partial last block competes with score 0, a guess: the file does not say) form the
      pool;
  - the best `index_topk` tokens of the pool outside the first 8 (sinks) and the last 128 (recent) keys, plus those
    (sparse_layout.py, decode_selection.py "mode 2"), ties to the lowest index (decode_selection.py);
  - K and V are held in NVFP4 (nvfp4_attention.py: "dequantizes it into FP16 MMA fragments"), q is not; the routing
    keys and queries are scored as NVFP4 ("block-scaled NVFP4 dot product", summary_scan.py);
  - a sparse layer that owns no K/V reads those of `kv_source_map[layer]` and the pool of the last pool layer before it
    (sparse_layout.py: "The other sparse layers select from the pool of the last indexer before them").
NVFP4 is the public format: groups of 16, elements E2M1, scale E4M3 = amax / 6 (the serving code does not define the
rounding of the scale; this is the usual recipe and the place a mismatch would first show).

Compares the residual after each layer (and with --full the logits) with `tona-ref --residuals-out`.

Usage: kolibri1.py MODEL-F32.gguf IDS.txt OURS.bin [--last K] [--full [LOGITS.bin]]
       OURS.bin: `tona-ref MODEL - --ids IDS.txt --last K --logits-out LOGITS.bin --residuals-out OURS.bin`
Prints the worst deviation per layer relative to the largest residual entry of the position; exit status 1 above TOL.
"""

import array
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kolibri1_sparse as sparse
from ministral3 import read_gguf  # the GGUF reader is generic

# 8 * 2^-24 * sqrt(N * K) as in tools/llama_reference.py, N <= 4 layers of 10 sequential products, K <= 512
TOL = 8 * 2.0**-24 * math.sqrt(42 * 512)


class Model:
    def __init__(self, path: str):
        self.meta, self.t, self.data = read_gguf(path)
        m = self.meta
        self.cache = {}
        self.n_layer = m["kolibri1.block_count"]
        self.n_head, self.n_kv = m["kolibri1.attention.head_count"], m["kolibri1.attention.head_count_kv"]
        self.hd = m["kolibri1.attention.key_length"]
        self.eps = m["kolibri1.attention.layer_norm_rms_epsilon"]
        self.base = m["kolibri1.rope.freq_base"]
        self.window = m["kolibri1.attention.sliding_window"]
        self.is_window = [bool(v) for v in m["kolibri1.attention.sliding_window_pattern"]]
        self.n_dense = m["kolibri1.leading_dense_block_count"]
        self.n_used = m["kolibri1.expert_used_count"]
        assert m["kolibri1.rope.dimension_count"] == self.hd and m["kolibri1.expert_gating_func"] == 2
        assert not m["kolibri1.expert_weights_norm"]
        self.k = [[] for _ in range(self.n_layer)]
        self.v = [[] for _ in range(self.n_layer)]
        self.src = list(m["kolibri1.attention.kv_source_map"])
        self.pool_block = m["kolibri1.attention.indexer.candidate_block_size"]
        self.pool_blocks = m["kolibri1.attention.indexer.candidate_top_k_blocks"]
        self.index_topk = m["kolibri1.attention.indexer.top_k"]
        self.is_pool = [bool(v) for v in m["kolibri1.attention.indexer.types"]]
        self.k0 = [[] for _ in range(self.n_layer)]  # raw routing keys (KV head 0) of the layers that own K/V
        self.pool = {}  # position -> pool mask of the last pool layer

    def w(self, name: str):
        if name not in self.cache:
            dims, ttype, off = self.t[name]
            assert ttype == 0, "F32 tensors only"
            a = array.array("f")
            a.frombytes(self.data[off : off + 4 * math.prod(dims)])
            self.cache[name] = a, dims
        return self.cache[name]

    def matvec(self, name: str, x, expert: int | None = None):
        w, dims = self.w(name)
        n_in, n_out = dims[0], dims[1]
        base = (expert or 0) * n_in * n_out
        return [sum(map(float.__mul__, w[base + o * n_in : base + (o + 1) * n_in], x)) for o in range(n_out)]

    def rms(self, x, name):
        w, _ = self.w(name)
        r = 1 / math.sqrt(sum(v * v for v in x) / len(x) + self.eps)
        return [x[i] * r * w[i] for i in range(len(x))]

    def rope(self, vec, pos):
        """NeoX pairing: dimension i rotates with i + hd / 2."""
        half = self.hd // 2
        out = list(vec)
        for i in range(half):
            f = self.base ** (-2.0 * i / self.hd)
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i] = vec[i] * c - vec[i + half] * s
            out[i + half] = vec[i] * s + vec[i + half] * c
        return out

    def attend(self, layer: int, q) -> list[float]:
        group = self.n_head // self.n_kv
        keys, vals = self.k[layer][-self.window :], self.v[layer][-self.window :]
        ctx = []
        for hh in range(self.n_head):
            g, qh = hh // group, q[hh * self.hd : (hh + 1) * self.hd]
            s = [sum(map(float.__mul__, qh, kk[g * self.hd : (g + 1) * self.hd])) / math.sqrt(self.hd) for kk in keys]
            top = max(s)
            e = [math.exp(a - top) for a in s]
            z = sum(e)
            ctx += [sum(e[t] / z * vals[t][g * self.hd + j] for t in range(len(e))) for j in range(self.hd)]
        return ctx

    def heads_of(self, x, n_heads: int, name: str):
        """Per-head RMSNorm of a projection."""
        return [y for i in range(n_heads) for y in self.rms(x[i * self.hd : (i + 1) * self.hd], name)]

    def rope_heads(self, x, n_heads: int, pos: int):
        return [y for i in range(n_heads) for y in self.rope(x[i * self.hd : (i + 1) * self.hd], pos)]

    def attention(self, layer: int, p: str, h, pos: int) -> list[float]:
        """The attention sub-layer up to the output projection (before the post norm)."""
        q = self.heads_of(self.matvec(p + "attn_q.weight", h), self.n_head, p + "attn_q_norm.weight")
        if self.is_window[layer]:
            k, v = (self.matvec(p + n, h) for n in ("attn_k.weight", "attn_v.weight"))
            k = self.rope_heads(self.heads_of(k, self.n_kv, p + "attn_k_norm.weight"), self.n_kv, pos)
            self.k[layer].append(k)
            self.v[layer].append(v)
            return self.matvec(p + "attn_output.weight", self.attend(layer, self.rope_heads(q, self.n_head, pos)))
        src = self.src[layer]
        if src == layer:  # owns K/V: NoPE, normalized keys; the cache is NVFP4, the routing keys stay raw
            k, v = (self.matvec(p + n, h) for n in ("attn_k.weight", "attn_v.weight"))
            k = self.heads_of(k, self.n_kv, p + "attn_k_norm.weight")
            self.k0[layer].append(k[: self.hd])
            self.k[layer].append(sparse.nvfp4(k))
            self.v[layer].append(sparse.nvfp4(v))
        return self.matvec(p + "attn_output.weight", self.sparse_context(layer, q, pos))

    def sparse_context(self, layer: int, q, pos: int) -> list[float]:
        src, n, hd = self.src[layer], pos + 1, self.hd
        n_route = min(12, self.n_head)  # vllm_backend.py GROUP_HEADS = 12: n_head / n_kv of the model (48 / 4)
        flat = sparse.nvfp4(q[: n_route * hd])
        q_route = [flat[i * hd : (i + 1) * hd] for i in range(n_route)]
        if self.is_pool[layer]:
            self.pool[pos] = sparse.stage_one(q_route, self.k0[src], n, self.pool_block, self.pool_blocks, hd)
        cells = sparse.select(q_route, self.k0[src], n, self.pool[pos], self.index_topk, hd)
        return sparse.attend(q, self.k[src], self.v[src], cells, (self.n_head, self.n_kv, hd))

    def swiglu(self, x, gate, up, down, expert=None):
        a, b = self.matvec(gate, x, expert), self.matvec(up, x, expert)
        return self.matvec(down, [u / (1 + math.exp(-u)) * v for u, v in zip(a, b, strict=True)], expert)

    def ffn(self, layer: int, x) -> list[float]:
        p = f"blk.{layer}."
        if layer < self.n_dense:
            return self.swiglu(x, p + "ffn_gate.weight", p + "ffn_up.weight", p + "ffn_down.weight")
        logits = self.matvec(p + "ffn_gate_inp.weight", x)
        bias, _ = self.w(p + "exp_probs_b.bias")
        key = [logits[e] + bias[e] for e in range(len(logits))]
        chosen = sorted(range(len(key)), key=lambda e: (-key[e], e))[: self.n_used]
        y = [0.0] * len(x)
        for e in chosen:
            out = self.swiglu(x, p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight", e)
            weight = 1 / (1 + math.exp(-logits[e]))
            y = [a + weight * b for a, b in zip(y, out, strict=True)]
        shared = self.swiglu(x, p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight")
        return [a + b for a, b in zip(y, shared, strict=True)]

    def step(self, token: int, pos: int, upto: int) -> list[list[float]]:
        emb, (d, _) = self.w("token_embd.weight")
        x = [float(v) for v in emb[token * d : (token + 1) * d]]
        out = []
        for layer in range(upto):
            p = f"blk.{layer}."
            h = self.rms(x, p + "attn_norm.weight")
            a = self.attention(layer, p, h, pos)
            a = self.rms(a, p + "post_attention_norm.weight")
            x = [u + v for u, v in zip(x, a, strict=True)]
            f = self.rms(self.ffn(layer, self.rms(x, p + "ffn_norm.weight")), p + "post_ffw_norm.weight")
            x = [u + v for u, v in zip(x, f, strict=True)]
            out.append(x)
        return out


def read_floats(path: str) -> array.array:
    raw = array.array("f")
    with open(path, "rb") as f:
        raw.frombytes(f.read())
    return raw


def relative(a, b) -> float:
    """Largest difference between two vectors relative to the largest entry of the second."""
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) / max(map(abs, b))


def compare(m: "Model", ids: list[int], last: int, upto: int, files: tuple) -> tuple[list[float], float]:
    """Worst deviation per layer and of the logits (when a logits file is given) over the last positions."""
    raw, theirs = (read_floats(f) if f else None for f in files)
    vocab = m.meta["kolibri1.vocab_size"]
    d = len(m.w("token_embd.weight")[0]) // vocab
    worst, worst_logit = [0.0] * upto, 0.0
    for pos, tok in enumerate(ids):
        res = m.step(tok, pos, upto)
        if pos < len(ids) - last:
            continue
        row = pos - (len(ids) - last)
        for layer in range(upto):
            at = row * m.n_layer * d + layer * d
            worst[layer] = max(worst[layer], relative(raw[at : at + d], res[layer]))
        if theirs is not None:
            logits = m.matvec("output.weight", m.rms(res[-1], "output_norm.weight"))
            at = 2 + row * (vocab + 1) + 1  # 2 header words, then per row an index and the logits
            worst_logit = max(worst_logit, relative(theirs[at : at + vocab], logits))
    return worst, worst_logit


def main() -> int:
    model, ids_file, ours = sys.argv[1:4]
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 24
    full = "--full" in sys.argv
    logits_file = sys.argv[sys.argv.index("--full") + 1] if full and sys.argv[-1] != "--full" else None
    with open(ids_file) as f:
        ids = [int(t) for t in f.read().split()]
    m = Model(model)
    upto = m.n_layer if full else m.is_window.index(False)  # without --full: the layers before the first sparse layer
    worst, worst_logit = compare(m, ids, last, upto, (ours, logits_file))
    for layer, dev in enumerate(worst):
        print(f"layer {layer}: worst relative deviation {dev:.2e} (tolerance {TOL:.2e})")
    if logits_file:
        print(f"logits: worst relative deviation {worst_logit:.2e} (tolerance {TOL:.2e})")
    bad = any(dev > TOL for dev in worst) or worst_logit > TOL
    where = "all layers" if full else "up to the first sparse layer"
    print(f"kolibri1 reference, {where}:", "DIFFERS" if bad else "identical within the tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
