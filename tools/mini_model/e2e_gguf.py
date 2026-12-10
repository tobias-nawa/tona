# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Builds a compact deterministic qwen35moe GGUF (~3 MB) for fast CPU full-stack integration tests.

Keeps the first E2E_KEEP_TOKENS tokens plus all special/control tokens and matching BPE merges from
data/mini-models/ornith.header.gguf.xz, paired with a 2-layer d=64 F32 shape (1 DeltaNet + 1 GatedAttn)
so CPU prefill of full tool prompts finishes in under 2 seconds. Standard library only.
"""

import os
import struct
from pathlib import Path
from typing import Any

from . import gguf_io, headers, qwen35moe, tensors

ROOT = Path(__file__).resolve().parents[2]
ORNITH_HEADER = ROOT / "data" / "mini-models" / "ornith.header.gguf.xz"
E2E_KEEP_TOKENS = 4096


def _decode_str_array(raw: bytes) -> list[str]:
    _, count = struct.unpack_from("<IQ", raw, 0)
    off = 12
    items: list[str] = []
    for _ in range(count):
        (length,) = struct.unpack_from("<Q", raw, off)
        off += 8
        items.append(raw[off : off + length].decode("utf-8", errors="surrogateescape"))
        off += length
    return items


def _decode_i32_array(raw: bytes) -> list[int]:
    _, count = struct.unpack_from("<IQ", raw, 0)
    return list(struct.unpack_from(f"<{count}i", raw, 12))


def _filter_merges(merges: list[str], kept: set[str]) -> list[str]:
    out: list[str] = []
    for merge in merges:
        sep = merge.find(" ", 1)
        if sep <= 0:
            continue
        left, right = merge[:sep], merge[sep + 1 :]
        if left in kept and right in kept and (left + right) in kept:
            out.append(merge)
    return out


def _compact_tokenizer_overrides(kv_map: dict[str, gguf_io.KV]) -> tuple[dict[str, Any], int]:
    tokens = _decode_str_array(kv_map["tokenizer.ggml.tokens"].raw)
    ttypes = _decode_i32_array(kv_map["tokenizer.ggml.token_type"].raw)
    merges = _decode_str_array(kv_map["tokenizer.ggml.merges"].raw)
    special_ids = {
        k: struct.unpack("<I", kv.raw)[0]
        for k, kv in kv_map.items()
        if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")
    }
    must_keep = set(special_ids.values())
    keep_ids = [i for i, t in enumerate(ttypes) if i < E2E_KEEP_TOKENS or t in (2, 3, 4) or i in must_keep]
    remap = {old: new for new, old in enumerate(keep_ids)}
    new_tokens = [tokens[i] for i in keep_ids]
    ov: dict[str, Any] = {
        "tokenizer.ggml.tokens": new_tokens,
        "tokenizer.ggml.token_type": [ttypes[i] for i in keep_ids],
        "tokenizer.ggml.merges": _filter_merges(merges, set(new_tokens)),
    }
    for key, old_id in special_ids.items():
        ov[key] = remap[old_id]
    return ov, len(new_tokens)


def build_e2e_gguf(out_path: Path, header_path: Path = ORNITH_HEADER, seed: int = 1) -> Path:
    """Writes the compact deterministic qwen35moe GGUF to out_path and returns it."""
    kvs, src_tensors = headers.load_header(str(header_path))
    kv_map = {kv.key: kv for kv in kvs}
    tok_ov, vocab = _compact_tokenizer_overrides(kv_map)
    shape = qwen35moe.Shape(
        vocab=vocab,
        n_layer=2,
        d=64,
        n_head=2,
        n_kv=1,
        head_dim=32,
        dn_k=1,
        dn_v=2,
        dn_head=32,
        dn_conv=4,
        full_interval=2,
        n_expert=4,
        n_used=2,
        expert_ff=64,
        shexp_ff=64,
        name="Mini Ornith E2E (random weights)",
        size_label="mini-e2e",
    )
    ov = qwen35moe.overrides(shape)
    ov.update(
        {
            "qwen35moe.block_count": shape.n_layer,
            "qwen35moe.nextn_predict_layers": 0,
            "qwen35moe.full_attention_interval": shape.full_interval,
            "qwen35moe.attention.key_length": shape.head_dim,
            "qwen35moe.attention.value_length": shape.head_dim,
            "qwen35moe.ssm.state_size": shape.dn_head,
            "qwen35moe.rope.dimension_count": 16,
            "qwen35moe.rope.dimension_sections": [4, 2, 2, 0],
            **tok_ov,
        }
    )
    # F32 (0) avoids quantized block-size padding on the tiny d=64 test shape.
    f32_types = {role: [0] for role in tensors.role_types(src_tensors)}
    builder = tensors.Builder(f32_types, seed=seed)
    builder.add("token_embd.weight", [shape.d, shape.vocab], ("s", 1.0))
    builder.add("output_norm.weight", [shape.d], ("norm",))
    builder.add("output.weight", [shape.d, shape.vocab], ("g", tensors.GAIN["output"]))
    for layer in range(shape.n_layer):
        qwen35moe.block(builder, shape, layer)
    out_kvs = [
        gguf_io.KV(kv.key, kv.vtype, kv.elem, gguf_io.encode_value(kv, ov[kv.key]) if kv.key in ov else kv.raw)
        for kv in kvs
        if not kv.key.startswith(qwen35moe.DROPPED_PREFIXES)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gguf_io.write_gguf(os.fspath(out_path), out_kvs, builder.out)
    return out_path
