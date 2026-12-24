#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Mistral 3 (Ministral) forward pass in double precision, standard library only, for the F32 mini model.

Written from the published descriptions and shares no code with the engine: RMSNorm; grouped-query attention with
interleaved rotary pairs; YaRN (Peng et al., 2023: the frequencies of the dimensions that turn fewer than beta_slow
times in the original context are divided by the factor, those above beta_fast stay, linear ramp in between; Mistral
sets the attention factor to 1); the query temperature of Llama 4 (1 + beta * ln(1 + floor(pos / original_context)));
SwiGLU feed-forward. Reads only F32 tensors.

Usage: ministral3.py MODEL-F32.gguf IDS.txt [--last K]   prints "position token logit" for the five largest logits
"""

import array
import math
import struct
import sys

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path: str) -> tuple[dict, dict, memoryview]:
    with open(path, "rb") as f:
        buf = memoryview(f.read())
    count, kvs = struct.unpack_from("<QQ", buf, 8)
    pos = 24

    def string(at):
        n = struct.unpack_from("<Q", buf, at)[0]
        return bytes(buf[at + 8 : at + 8 + n]).decode(), at + 8 + n

    def value(at, vtype):
        if vtype == 8:
            return string(at)
        if vtype == 9:
            etype, n = struct.unpack_from("<IQ", buf, at)
            at += 12
            out = []
            for _ in range(n):
                v, at = value(at, etype)
                out.append(v)
            return out, at
        fmt = SCALARS[vtype]
        return struct.unpack_from(fmt, buf, at)[0], at + struct.calcsize(fmt)

    meta = {}
    for _ in range(kvs):
        key, pos = string(pos)
        vtype = struct.unpack_from("<I", buf, pos)[0]
        meta[key], pos = value(pos + 4, vtype)
    tensors = {}
    for _ in range(count):
        name, pos = string(pos)
        nd = struct.unpack_from("<I", buf, pos)[0]
        dims = struct.unpack_from(f"<{nd}Q", buf, pos + 4)
        ttype, off = struct.unpack_from("<IQ", buf, pos + 4 + 8 * nd)
        pos += 4 + 8 * nd + 12
        tensors[name] = (dims, ttype, off)
    return meta, tensors, buf[(pos + 31) // 32 * 32 :]


class Model:
    def __init__(self, path: str):
        self.meta, self.t, self.data = read_gguf(path)
        self.cache = {}
        m = self.meta
        self.n_layer = m["mistral3.block_count"]
        self.n_head, self.n_kv = m["mistral3.attention.head_count"], m["mistral3.attention.head_count_kv"]
        self.hd = m["mistral3.attention.key_length"]
        self.eps = m["mistral3.attention.layer_norm_rms_epsilon"]
        base, factor = m["mistral3.rope.freq_base"], m["mistral3.rope.scaling.factor"]
        self.orig = m["mistral3.rope.scaling.original_context_length"]
        self.beta = m["mistral3.attention.temperature_scale"]
        fast, slow = m["mistral3.rope.scaling.yarn_beta_fast"], m["mistral3.rope.scaling.yarn_beta_slow"]
        dim = self.hd

        def correction(rotations):  # the dimension that turns `rotations` times in the original context
            return dim * math.log(self.orig / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = max(math.floor(correction(fast)), 0), min(math.ceil(correction(slow)), dim - 1)
        high = high + 0.001 if low == high else high
        self.inv = []
        for i in range(dim // 2):
            f = base ** (-2.0 * i / dim)
            ramp = min(max((i - low) / (high - low), 0.0), 1.0)
            self.inv.append(f * (ramp / factor + (1 - ramp)))
        self.k = [[] for _ in range(self.n_layer)]
        self.v = [[] for _ in range(self.n_layer)]

    def w(self, name: str):
        if name in self.cache:
            return self.cache[name]
        dims, ttype, off = self.t[name]
        assert ttype == 0, "F32 tensors only"
        n = math.prod(dims)
        a = array.array("f")
        a.frombytes(self.data[off : off + 4 * n])
        self.cache[name] = a, dims
        return a, dims

    def matvec(self, name: str, x: list[float]) -> list[float]:
        w, (n_in, n_out) = self.w(name)
        return [sum(map(float.__mul__, w[o * n_in : (o + 1) * n_in], x)) for o in range(n_out)]

    def rms(self, x, name):
        w, _ = self.w(name)
        r = 1 / math.sqrt(sum(v * v for v in x) / len(x) + self.eps)
        return [x[i] * r * w[i] for i in range(len(x))]

    def rope(self, vec, pos, scale):
        out = list(vec)
        for i, f in enumerate(self.inv):
            c, s = math.cos(pos * f) * scale, math.sin(pos * f) * scale
            x0, x1 = vec[2 * i], vec[2 * i + 1]
            out[2 * i], out[2 * i + 1] = x0 * c - x1 * s, x0 * s + x1 * c
        return out

    def attend(self, layer: int, q: list[float], group: int) -> list[float]:
        """Softmax attention of every head over the cached keys of the layer."""
        ctx = []
        for hh in range(self.n_head):
            g = hh // group
            qh = q[hh * self.hd : (hh + 1) * self.hd]
            keys = self.k[layer]
            s = [sum(map(float.__mul__, qh, kk[g * self.hd : (g + 1) * self.hd])) / math.sqrt(self.hd) for kk in keys]
            top = max(s)
            e = [math.exp(a - top) for a in s]
            z = sum(e)
            for j in range(self.hd):
                ctx.append(sum(e[t] / z * self.v[layer][t][g * self.hd + j] for t in range(len(e))))
        return ctx

    def step(self, token: int, pos: int, want_logits: bool) -> list[float] | None:
        emb, (d, _) = self.w("token_embd.weight")
        x = [float(v) for v in emb[token * d : (token + 1) * d]]
        scale = 1.0 if pos < self.orig else 1 + self.beta * math.log(1 + pos // self.orig)
        group = self.n_head // self.n_kv
        for layer in range(self.n_layer):
            p = f"blk.{layer}."
            h = self.rms(x, p + "attn_norm.weight")
            q, k, v = (self.matvec(p + n, h) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
            q = [y for i in range(self.n_head) for y in self.rope(q[i * self.hd : (i + 1) * self.hd], pos, scale)]
            k = [y for i in range(self.n_kv) for y in self.rope(k[i * self.hd : (i + 1) * self.hd], pos, 1.0)]
            self.k[layer].append(k)
            self.v[layer].append(v)
            ctx = self.attend(layer, q, group)
            o = self.matvec(p + "attn_output.weight", ctx)
            x = [a + b for a, b in zip(x, o, strict=True)]
            h = self.rms(x, p + "ffn_norm.weight")
            gate, up = self.matvec(p + "ffn_gate.weight", h), self.matvec(p + "ffn_up.weight", h)
            act = [a / (1 + math.exp(-a)) * b for a, b in zip(gate, up, strict=True)]
            x = [a + b for a, b in zip(x, self.matvec(p + "ffn_down.weight", act), strict=True)]
        if not want_logits:
            return None
        return self.matvec("output.weight", self.rms(x, "output_norm.weight"))


def main() -> None:
    model, ids_file = sys.argv[1], sys.argv[2]
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 24
    with open(ids_file) as f:
        ids = [int(t) for t in f.read().split()]
    m = Model(model)
    for pos, tok in enumerate(ids):
        row = m.step(tok, pos, pos >= len(ids) - last)
        if row is not None:
            for t in sorted(range(len(row)), key=row.__getitem__, reverse=True)[:5]:
                print(pos, t, f"{row[t]:.6f}")


if __name__ == "__main__":
    main()
