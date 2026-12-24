# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The mini Bienenelfe (Kolibri 1.1, GGUF architecture kolibri1): shapes, key overrides and tensor list.

Covers what is special about the architecture: window layers with RoPE beside sparse (indexed, no RoPE) layers, a pool
layer that scores key blocks, a sparse layer that reads the K/V of an earlier one (no K/V tensors of its own), two
leading dense layers, sigmoid-routed MoE with a selection bias and an ungated shared expert, and the norms after every
sub-block. The window is 32 keys (the real 513), the pool blocks hold 4 keys, the pool 160 keys and the indexer keeps
16, so that runs of 176 tokens reach the window edge, the pool and the selection; the 8 sink and 128 recent keys are
fixed by the format.
Names and shape rules: engine/models/kolibri1/kolibri1.cpp.
"""

from dataclasses import dataclass

from . import tensors
from .gguf_io import OutTensor
from .shapes import DROPPED_PREFIXES  # noqa: F401  (re-exported: the same keys are dropped)

PREFIX = "kolibri1."


@dataclass(frozen=True)
class Shape:
    vocab: int = 128000  # as the reference: tokenizer and chat tokens stay the same
    d: int = 256
    # One letter per layer: w window attention, s sparse attention that owns its K/V, c sparse attention that reads the
    # K/V of the last owning sparse layer. The first sparse layer scores the pool.
    pattern: str = "wwwwswwwwc"
    n_dense: int = 2
    dense_ff: int = 512
    n_head: int = 12
    n_kv: int = 4
    head_dim: int = 64
    window: int = 32
    n_expert: int = 24
    n_used: int = 6
    expert_ff: int = 256
    shexp_ff: int = 256
    index_topk: int = 16
    pool_block: int = 4
    # 160 keys, the model's 1024 blocks of 16 scaled down: up to 160 keys the pool is every key and the indexer scores
    # token by token, beyond that blocks of 4 are summarized. It lies just above the 152 keys (16 + 8 sinks + 128
    # recent) from which the selection starts, so a run of 176 keys sees the selection on both sides of the switch.
    pool_blocks: int = 40
    name: str = "Mini Bienenelfe (random weights)"
    size_label: str = "mini"

    @property
    def n_layer(self) -> int:
        return len(self.pattern)

    def owns_kv(self, layer: int) -> bool:
        return self.pattern[layer] != "c"

    def kv_source(self) -> list[int]:
        last, out = 0, []
        for layer, kind in enumerate(self.pattern):
            last = layer if kind == "s" else last
            out.append(last if kind == "c" else layer)
        return out


def overrides(s: Shape) -> dict:
    return {
        PREFIX + "block_count": s.n_layer,
        PREFIX + "embedding_length": s.d,
        PREFIX + "feed_forward_length": s.dense_ff,
        PREFIX + "attention.head_count": s.n_head,
        PREFIX + "attention.head_count_kv": s.n_kv,
        PREFIX + "attention.key_length": s.head_dim,
        PREFIX + "attention.value_length": s.head_dim,
        PREFIX + "rope.dimension_count": s.head_dim,
        PREFIX + "attention.sliding_window": s.window,
        PREFIX + "attention.sliding_window_pattern": [k == "w" for k in s.pattern],
        PREFIX + "attention.indexer.types": [k == "s" and i == s.pattern.index("s") for i, k in enumerate(s.pattern)],
        PREFIX + "attention.kv_source_map": s.kv_source(),
        PREFIX + "attention.indexer.top_k": s.index_topk,
        PREFIX + "attention.indexer.candidate_block_size": s.pool_block,
        PREFIX + "attention.indexer.candidate_top_k_blocks": s.pool_blocks,
        PREFIX + "leading_dense_block_count": s.n_dense,
        PREFIX + "expert_count": s.n_expert,
        PREFIX + "expert_used_count": s.n_used,
        PREFIX + "expert_feed_forward_length": s.expert_ff,
        PREFIX + "expert_shared_feed_forward_length": s.shexp_ff,
        "general.name": s.name,
        "general.size_label": s.size_label,
    }


def attention(b: tensors.Builder, s: Shape, p: str, layer: int) -> None:
    d, hd, gain = s.d, s.head_dim, tensors.GAIN
    b.add(p + "attn_q.weight", [d, s.n_head * hd], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_q_norm.weight", [hd], ("norm",), layer)
    b.add(p + "attn_output.weight", [s.n_head * hd, d], ("g", gain["attn_out"]), layer)
    if s.owns_kv(layer):
        b.add(p + "attn_k.weight", [d, s.n_kv * hd], ("g", gain["proj_in"]), layer)
        b.add(p + "attn_v.weight", [d, s.n_kv * hd], ("g", gain["proj_in"]), layer)
        b.add(p + "attn_k_norm.weight", [hd], ("norm",), layer)


def ffn(b: tensors.Builder, s: Shape, p: str, layer: int) -> None:
    d, gain = s.d, tensors.GAIN
    if layer < s.n_dense:
        b.add(p + "ffn_gate.weight", [d, s.dense_ff], ("g", gain["shexp_in"]), layer)
        b.add(p + "ffn_up.weight", [d, s.dense_ff], ("g", gain["shexp_in"]), layer)
        b.add(p + "ffn_down.weight", [s.dense_ff, d], ("g", gain["shexp_out"]), layer)
        return
    ff = s.expert_ff
    b.add(p + "ffn_gate_inp.weight", [d, s.n_expert], ("g", gain["router"]), layer)
    b.add(p + "exp_probs_b.bias", [s.n_expert], ("uni", -0.05, 0.05), layer)
    b.add(p + "ffn_gate_exps.weight", [d, ff, s.n_expert], ("g", gain["exps_in"]), layer)
    b.add(p + "ffn_up_exps.weight", [d, ff, s.n_expert], ("g", gain["exps_in"]), layer, "ffn_gate_exps.weight")
    b.add(p + "ffn_down_exps.weight", [ff, d, s.n_expert], ("g", gain["exps_out"]), layer)
    b.add(p + "ffn_gate_shexp.weight", [d, s.shexp_ff], ("g", gain["shexp_in"]), layer)
    b.add(p + "ffn_up_shexp.weight", [d, s.shexp_ff], ("g", gain["shexp_in"]), layer)
    b.add(p + "ffn_down_shexp.weight", [s.shexp_ff, d], ("g", gain["shexp_out"]), layer)


def block(b: tensors.Builder, s: Shape, layer: int) -> None:
    p = f"blk.{layer}."
    for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
        b.add(p + name + ".weight", [s.d], ("norm",), layer)
    attention(b, s, p, layer)
    ffn(b, s, p, layer)


def model_tensors(s: Shape, types: dict[str, list[int]], seed: int) -> list[OutTensor]:
    b = tensors.Builder(types, seed)
    b.add("token_embd.weight", [s.d, s.vocab], ("s", 1.0))
    b.add("output_norm.weight", [s.d], ("norm",))
    b.add("output.weight", [s.d, s.vocab], ("g", tensors.GAIN["output"]))
    for layer in range(s.n_layer):
        block(b, s, layer)
    return b.out
