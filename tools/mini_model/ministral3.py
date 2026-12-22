# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The mini Ministral 3 (GGUF architecture mistral3): shapes, key overrides and tensor list.

Dense attention only: grouped-query attention with YaRN RoPE and the Llama-4 temperature scale on the queries, and a
SwiGLU FFN. The mini model sets the YaRN original context to 64 positions (the real one is 16,384), so a run of 128
tokens passes it and the temperature scale takes effect on the second half; everything else follows the real file.
Names and shape rules: engine/models/ministral3/ministral3.cpp.
"""

from dataclasses import dataclass

from . import tensors
from .gguf_io import OutTensor
from .shapes import DROPPED_PREFIXES  # noqa: F401  (re-exported: the same keys are dropped)

PREFIX = "mistral3."


@dataclass(frozen=True)
class Shape:
    vocab: int = 131072  # as the reference: tokenizer and chat tokens stay the same
    n_layer: int = 6
    d: int = 256
    d_ff: int = 512
    n_head: int = 4
    n_kv: int = 2
    head_dim: int = 128
    yarn_orig_ctx: int = 64
    name: str = "Mini Ministral 3 (random weights)"
    size_label: str = "mini"


def overrides(s: Shape) -> dict:
    return {
        PREFIX + "block_count": s.n_layer,
        PREFIX + "embedding_length": s.d,
        PREFIX + "feed_forward_length": s.d_ff,
        PREFIX + "attention.head_count": s.n_head,
        PREFIX + "attention.head_count_kv": s.n_kv,
        PREFIX + "rope.scaling.original_context_length": s.yarn_orig_ctx,
        "general.name": s.name,
        "general.size_label": s.size_label,
    }


def block(b: tensors.Builder, s: Shape, layer: int) -> None:
    p, d, hd, gain = f"blk.{layer}.", s.d, s.head_dim, tensors.GAIN
    b.add(p + "attn_norm.weight", [d], ("norm",), layer)
    b.add(p + "attn_q.weight", [d, s.n_head * hd], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_k.weight", [d, s.n_kv * hd], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_v.weight", [d, s.n_kv * hd], ("g", gain["proj_in"]), layer)
    b.add(p + "attn_output.weight", [s.n_head * hd, d], ("g", gain["attn_out"]), layer)
    b.add(p + "ffn_norm.weight", [d], ("norm",), layer)
    b.add(p + "ffn_gate.weight", [d, s.d_ff], ("g", gain["shexp_in"]), layer)
    b.add(p + "ffn_up.weight", [d, s.d_ff], ("g", gain["shexp_in"]), layer, "ffn_gate.weight")
    b.add(p + "ffn_down.weight", [s.d_ff, d], ("g", gain["shexp_out"]), layer)


def model_tensors(s: Shape, types: dict[str, list[int]], seed: int) -> list[OutTensor]:
    b = tensors.Builder(types, seed)
    b.add("token_embd.weight", [s.d, s.vocab], ("s", 1.0))
    b.add("output_norm.weight", [s.d], ("norm",))
    b.add("output.weight", [s.d, s.vocab], ("g", tensors.GAIN["output"]))
    for layer in range(s.n_layer):
        block(b, s, layer)
    return b.out
