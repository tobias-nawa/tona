#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Bienenelfe (GGUF architecture kolibri1) in double precision up to the first sparse layer, standard library only.

Written from the publisher's model card (Aleph Alpha, Bienenelfe 1.1), the sizes and flags stored in the GGUF
(`kolibri1.*` keys), and the descriptions in the publisher's serving code (aleph-alpha-inference: sandwich norms around
attention and FFN, per-head RMSNorm of q and k, RoPE on the sliding-window layers only, sigmoid-logit-add routing). It
shares no code with the engine.

What this proves: the embedding, the sliding-window layers (grouped-query attention over the last `sliding_window`
positions including the current one, q and k RMSNorm, NeoX rotary pairs, softmax scale 1/sqrt(head_dim)), the sandwich
norms, the dense feed-forward of the leading layers, the sigmoid router (top-k over logit + bias, weights are the
unbiased sigmoid of the chosen logits, not normalized) and the ungated shared expert. It compares the residual after
each of those layers with `tona-ref --residuals-out`.

What is not covered, and why (each point is missing from the published description, so nothing is guessed):
  - the sparse layers (indexer): the model card says only "each query attends to 2,048 selected keys"; the serving code
    gives the sink count (8), the recent window (128), the lowest-index rule on ties and the ReLU sum over the heads of
    the first K/V group, but not how the pooled keys are formed (mean before or after the K normalization), whether the
    first stage runs for contexts shorter than the pool, or the softmax scale of the sparse layers;
  - the layers that read another layer's K/V (same reason), and the logits that depend on them.
The comparison therefore stops at the input of the first sparse layer.

Usage: kolibri1.py MODEL-F32.gguf IDS.txt OURS.bin [--last K]
       OURS.bin: `tona-ref MODEL - --ids IDS.txt --last K --logits-out X --residuals-out OURS.bin`
Prints the worst deviation per layer relative to the largest residual entry of the position; exit status 1 above TOL.
"""

import array
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
            q, k, v = (self.matvec(p + n, h) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
            q = [
                y
                for i in range(self.n_head)
                for y in self.rope(self.rms(q[i * self.hd : (i + 1) * self.hd], p + "attn_q_norm.weight"), pos)
            ]
            k = [
                y
                for i in range(self.n_kv)
                for y in self.rope(self.rms(k[i * self.hd : (i + 1) * self.hd], p + "attn_k_norm.weight"), pos)
            ]
            self.k[layer].append(k)
            self.v[layer].append(v)
            a = self.matvec(p + "attn_output.weight", self.attend(layer, q))
            a = self.rms(a, p + "post_attention_norm.weight")
            x = [u + v for u, v in zip(x, a, strict=True)]
            f = self.rms(self.ffn(layer, self.rms(x, p + "ffn_norm.weight")), p + "post_ffw_norm.weight")
            x = [u + v for u, v in zip(x, f, strict=True)]
            out.append(x)
        return out


def main() -> int:
    model, ids_file, ours = sys.argv[1:4]
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 24
    with open(ids_file) as f:
        ids = [int(t) for t in f.read().split()]
    m = Model(model)
    upto = m.is_window.index(False)  # layers before the first sparse layer
    raw = array.array("f")
    with open(ours, "rb") as f:
        raw.frombytes(f.read())
    d = len(m.w("token_embd.weight")[0]) // m.meta["kolibri1.vocab_size"]
    per_step = m.n_layer * d
    worst = [0.0] * upto
    for pos, tok in enumerate(ids):
        res = m.step(tok, pos, upto)
        if pos < len(ids) - last:
            continue
        base = (pos - (len(ids) - last)) * per_step
        for layer in range(upto):
            mine = raw[base + layer * d : base + (layer + 1) * d]
            scale = max(abs(v) for v in res[layer])
            worst[layer] = max(worst[layer], max(abs(a - b) for a, b in zip(mine, res[layer], strict=True)) / scale)
    for layer, dev in enumerate(worst):
        print(f"layer {layer}: worst relative deviation {dev:.2e} (tolerance {TOL:.2e})")
    bad = any(dev > TOL for dev in worst)
    print("kolibri1 reference up to the first sparse layer:", "DIFFERS" if bad else "identical within the tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
