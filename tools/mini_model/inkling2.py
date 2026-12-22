# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The mini Inkling 2 (GGUF architecture inkling2_loop): shapes, key overrides and tensor list.

Covers what is special about the architecture: layers repeated by the loop (a core of two depth blocks run twice, so
the later pass reads the messages of the bank through the controllers), local layers with a sliding window beside
global layers with their own input norms and dynamic convolution taps, no RoPE (a rank-16 relative bias carries the
positions), the depth attention over the residual blocks, and the sigmoid-routed MoE with one fused gate and up tensor.
The window is 32 positions (the real 1,024), and the length scale of the attention starts at 64 positions (the real
8,192), so runs of 128 tokens reach the window edge and the scale. Tokenizer and chat template come from the real
header. Names and shape rules: engine/models/inkling/inkling2_loop.cpp.
"""

from dataclasses import dataclass

from . import blocks, fast, tensors
from .gguf_io import OutTensor
from .shapes import DROPPED_PREFIXES  # noqa: F401  (re-exported: the same keys are dropped)

PREFIX = "inkling2_loop."


@dataclass(frozen=True)
class Shape:
    vocab: int = 201024  # padded rows as in the reference; the tokenizer keeps its 200,058 tokens
    d: int = 256
    n_layer: int = 12
    n_head: int = 4
    n_kv: int = 2
    head_dim: int = 128
    window: int = 32
    conv: int = 4
    rel: int = 16
    res_block: int = 3  # every third layer is global; a residual block is three layers
    loop_start: int = 3
    loop_end: int = 9
    loop_count: int = 2
    gate_rank: int = 16
    n_expert: int = 16
    n_used: int = 4
    expert_ff: int = 256
    log_floor: int = 64
    name: str = "Mini Inkling 2 (random weights)"
    size_label: str = "mini"

    def is_global(self, layer: int) -> bool:
        return layer % self.res_block == self.res_block - 1

    def in_core(self, layer: int) -> bool:
        return self.loop_start <= layer < self.loop_end


def overrides(s: Shape) -> dict:
    p = PREFIX
    return {
        p + "block_count": s.n_layer,
        p + "embedding_length": s.d,
        p + "feed_forward_length": s.expert_ff,
        p + "attention.head_count": [s.n_head] * s.n_layer,
        p + "attention.head_count_kv": [s.n_kv] * s.n_layer,
        p + "expert_count": s.n_expert,
        p + "expert_used_count": s.n_used,
        p + "expert_feed_forward_length": s.expert_ff,
        p + "attention.sliding_window": s.window,
        p + "attention.sliding_window_pattern": [not s.is_global(layer) for layer in range(s.n_layer)],
        p + "attention.relative_length": s.rel,
        p + "attention.relative_extent": s.window,
        p + "attention.log_scale_floor": s.log_floor,
        p + "attn_res.block_size": s.res_block,
        p + "loop.start": s.loop_start,
        p + "loop.end": s.loop_end,
        p + "loop.count": s.loop_count,
        p + "loop.gate_rank": s.gate_rank,
        "general.name": s.name,
        "general.size_label": s.size_label,
    }


class Builder(tensors.Builder):
    @staticmethod
    def _data(ttype: int, n: int, fan_in: int, gen: tuple, rng) -> bytes:
        if ttype == blocks.BF16 and gen[0] in ("g", "s") and n >= 1 << 16:  # the embedding: 51 M values
            sigma = blocks.sigma_of(fan_in, gen[1]) if gen[0] == "g" else gen[1]
            return fast.bf16_bytes(rng, n, sigma)
        return tensors.Builder._data(ttype, n, fan_in, gen, rng)


def attention(b: Builder, s: Shape, p: str, layer: int) -> None:
    d, hd, gain = s.d, s.head_dim, tensors.GAIN
    q, kv = s.n_head * hd, s.n_kv * hd
    for name, width in (("q", q), ("gate", q), ("k", kv), ("v", kv)):
        b.add(f"{p}attn_{name}.weight", [d, width], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_output.weight", [q, d], ("g", gain["attn_out"]), layer)
    b.add(p + "attn_q_clip.weight", [hd, s.n_head], ("norm",), layer)
    b.add(p + "attn_sink_proj.weight", [d, s.n_head], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_rel.weight", [d, s.rel * s.n_head], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_rel_bias.weight", [s.rel, s.window], ("s", 0.5), layer)
    b.add(p + "attn_rel_clip.weight", [s.rel, s.n_head], ("norm",), layer)
    for name, width in (("k_conv", kv), ("v_conv", kv), ("post_conv", d)):
        b.add(f"{p}attn_{name}.weight", [s.conv, width], ("s", 0.5), layer)
    b.add(p + "ffn_post_conv.weight", [s.conv, d], ("s", 0.5), layer)
    if not s.is_global(layer):
        b.add(p + "attn_norm.weight", [d], ("norm",), layer)
        return
    for name in ("q", "k", "v"):
        b.add(f"{p}attn_{name}_inp_norm.weight", [d], ("norm",), layer)
    b.add(p + "attn_k_conv_proj.weight", [d, s.conv * s.n_kv], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_v_conv_proj.weight", [d, s.conv * s.n_kv], ("g", gain["proj_in"]), layer)


def experts(b: Builder, s: Shape, p: str, layer: int) -> None:
    d, ff, gain = s.d, s.expert_ff, tensors.GAIN
    b.add(p + "ffn_norm.weight", [d], ("norm",), layer)
    b.add(p + "ffn_gate_inp.weight", [d, s.n_expert], ("g", gain["router"]), layer)
    b.add(p + "exp_probs_b.bias", [s.n_expert], ("uni", -0.05, 0.05), layer)
    b.add(p + "ffn_gate_up_exps.weight", [d, 2 * ff, s.n_expert], ("g", gain["exps_in"]), layer)
    b.add(p + "ffn_down_exps.weight", [ff, d, s.n_expert], ("g", gain["exps_out"]), layer)


def loop_controllers(b: Builder, s: Shape, p: str, layer: int) -> None:
    d, r = s.d, s.gate_rank
    b.add(p + "loop_msg_query.weight", [d, 4], ("s", 0.5), layer)
    for name in ("q", "k", "v", "ffn"):
        b.add(f"{p}loop_{name}_ctrl_down.weight", [2 * d, r], ("g", 1.0), layer)
        b.add(f"{p}loop_{name}_ctrl_gain.weight", [r, d], ("g", 1.0), layer)
        b.add(f"{p}loop_{name}_ctrl_forget.weight", [r, d], ("g", 1.0), layer)


def block(b: Builder, s: Shape, layer: int) -> None:
    p = f"blk.{layer}."
    attention(b, s, p, layer)
    if layer > 0:
        shape = [s.d, 3] if s.is_global(layer) else [s.d]
        b.add(p + "attn_res_query.weight", shape, ("s", 0.5), layer)
    b.add(p + "ffn_res_query.weight", [s.d], ("s", 0.5), layer)
    experts(b, s, p, layer)
    if s.in_core(layer):
        loop_controllers(b, s, p, layer)


def model_tensors(s: Shape, types: dict[str, list[int]], seed: int) -> list[OutTensor]:
    b = Builder(types, seed)
    b.add("token_embd.weight", [s.d, s.vocab], ("s", 1.0))
    b.add("token_embd_norm.weight", [s.d], ("norm",))
    b.add("output_norm.weight", [s.d], ("norm",))
    b.add("output_res_query.weight", [s.d], ("s", 0.5))
    b.add("output.weight", [s.d, s.vocab], ("g", tensors.GAIN["output"]))
    for layer in range(s.n_layer):
        block(b, s, layer)
    return b.out
