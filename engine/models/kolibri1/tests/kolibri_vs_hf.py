#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Mini Kolibri: Transformers (Kolibri1_1ForCausalLM, random weights) against the CPU reference of tona-ref-dump.

Usage: engine/tests/kolibri_vs_hf.py TONA_REF_DUMP WORKDIR [--lengths 100,200,600] [--seed 1]
Writes the random model as a GGUF (F32, arch kolibri1) into WORKDIR, runs both on the same ids and compares the
logits of every position: median, 95th percentile and maximum difference and top-1 agreement. The mini config keeps
the structure of the real model (4:1 window and indexed layers, shared K/V, pool layers, dense prefix, shared expert)
with small sizes, but the real head dimension 128 (a 64-dimension RoPE table would not cover it): window 33,
index_topk 16, pool of 16 blocks of 16 keys. A context of 100 keys needs no selection, 200 selects the top keys, 600
also selects a pool. Development tool: needs torch, transformers 5.24.x, numpy and gguf (a venv under work/).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from transformers import Kolibri1_1Config, Kolibri1_1ForCausalLM

CFG = {
    "vocab_size": 200,
    "hidden_size": 64,
    "num_hidden_layers": 15,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "mlp_only_intermediate_size": 48,
    "num_experts": 16,
    "num_experts_per_tok": 3,
    "sliding_window": 33,
    "index_topk": 16,
    "index_pool_size": 256,
    "index_compression": 16,
    "max_position_embeddings": 4096,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
}


def tensors(sd, cfg):
    """Hugging Face names and layouts to GGUF names; matrices keep (out, in), gguf-py reverses the dims."""
    out = {
        "token_embd.weight": sd["model.embed_tokens.weight"],
        "output_norm.weight": sd["model.norm.weight"],
        "output.weight": sd["lm_head.weight"],
    }
    ff = cfg.moe_intermediate_size
    for i in range(cfg.num_hidden_layers):
        p, g = f"model.layers.{i}.", f"blk.{i}."
        pairs = {
            "input_layernorm": "attn_norm",
            "post_self_attn_layernorm": "post_attention_norm",
            "post_attention_layernorm": "ffn_norm",
            "post_mlp_layernorm": "post_ffw_norm",
            "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k",
            "self_attn.v_proj": "attn_v",
            "self_attn.o_proj": "attn_output",
            "self_attn.q_norm": "attn_q_norm",
            "self_attn.k_norm": "attn_k_norm",
        }
        for hf, name in pairs.items():
            if p + hf + ".weight" in sd:
                out[g + name + ".weight"] = sd[p + hf + ".weight"]
        if i in cfg.mlp_only_layers:
            for hf, name in {"gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}.items():
                out[g + name + ".weight"] = sd[p + f"mlp.{hf}.weight"]
            continue
        gate_up = sd[p + "mlp.experts.gate_up_proj"]
        out[g + "ffn_gate_exps.weight"] = gate_up[:, :ff, :]
        out[g + "ffn_up_exps.weight"] = gate_up[:, ff:, :]
        out[g + "ffn_down_exps.weight"] = sd[p + "mlp.experts.down_proj"]
        out[g + "ffn_gate_inp.weight"] = sd[p + "mlp.gate.weight"]
        out[g + "exp_probs_b.bias"] = sd[p + "mlp.gate.e_score_correction_bias"]
        for hf, name in {
            "gate_proj": "ffn_gate_shexp",
            "up_proj": "ffn_up_shexp",
            "down_proj": "ffn_down_shexp",
        }.items():
            out[g + name + ".weight"] = sd[p + f"mlp.shared_experts.{hf}.weight"]
    return out


def write_gguf(path, cfg, sd):
    w = gguf.GGUFWriter(str(path), "kolibri1")
    n = cfg.num_hidden_layers
    w.add_uint32("kolibri1.block_count", n)
    w.add_uint32("kolibri1.context_length", cfg.max_position_embeddings)
    w.add_uint32("kolibri1.embedding_length", cfg.hidden_size)
    w.add_uint32("kolibri1.feed_forward_length", cfg.mlp_only_intermediate_size)
    w.add_uint32("kolibri1.attention.head_count", cfg.num_attention_heads)
    w.add_uint32("kolibri1.attention.head_count_kv", cfg.num_key_value_heads)
    w.add_float32("kolibri1.rope.freq_base", 10000.0)
    w.add_float32("kolibri1.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    w.add_uint32("kolibri1.expert_count", cfg.num_experts)
    w.add_uint32("kolibri1.expert_used_count", cfg.num_experts_per_tok)
    w.add_uint32("kolibri1.attention.key_length", cfg.head_dim)
    w.add_uint32("kolibri1.attention.value_length", cfg.head_dim)
    w.add_uint32("kolibri1.vocab_size", cfg.vocab_size)
    w.add_uint32("kolibri1.rope.dimension_count", cfg.head_dim)
    w.add_uint32("kolibri1.expert_shared_count", 1)
    w.add_uint32("kolibri1.expert_feed_forward_length", cfg.moe_intermediate_size)
    w.add_uint32("kolibri1.leading_dense_block_count", len(cfg.mlp_only_layers))
    w.add_bool("kolibri1.expert_weights_norm", False)
    w.add_uint32("kolibri1.attention.sliding_window", cfg.sliding_window)
    w.add_uint32("kolibri1.expert_shared_feed_forward_length", cfg.shared_expert_intermediate_size)
    w.add_array("kolibri1.attention.sliding_window_pattern", [t == "sliding_attention" for t in cfg.layer_types])
    w.add_uint32("kolibri1.expert_gating_func", 2)
    w.add_array("kolibri1.attention.indexer.types", [i in cfg.index_layers for i in range(n)])
    w.add_array("kolibri1.attention.kv_source_map", list(cfg.kv_source_layers))
    w.add_uint32("kolibri1.attention.indexer.top_k", cfg.index_topk)
    w.add_uint32("kolibri1.attention.indexer.candidate_block_size", cfg.index_compression)
    w.add_uint32("kolibri1.attention.indexer.candidate_top_k_blocks", cfg.index_pool_size // cfg.index_compression)
    for name, t in tensors(sd, cfg).items():
        w.add_tensor(name, np.ascontiguousarray(t.detach().float().numpy()))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read_dump(path):
    raw = np.fromfile(path, dtype=np.uint8)
    vocab, count = np.frombuffer(raw[:8], dtype=np.uint32)
    rows = raw[8:].reshape(count, 4 + 4 * vocab)
    return np.frombuffer(rows[:, 4:].tobytes(), dtype=np.float32).reshape(count, vocab)


def build_model(seed):
    """The random mini model, perturbed so that every branch matters."""
    torch.manual_seed(seed)
    cfg = Kolibri1_1Config(**CFG)
    model = Kolibri1_1ForCausalLM(cfg).eval()
    # Random init leaves the router bias at zero and the norms at one: perturb so every branch matters
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "q_proj" in name or "k_proj" in name:
                p.mul_(8)  # sharper attention and indexer scores than the 0.02 init gives
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(0.5 * torch.randn_like(b))
        for layer in model.model.layers:
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.weight.copy_(layer.mlp.gate.weight * 20)
    return cfg, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tona_ref_dump")
    ap.add_argument("workdir")
    ap.add_argument("--lengths", default="100,200,600")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    cfg, model = build_model(a.seed)
    sd = {k: v.float() for k, v in {**dict(model.named_parameters()), **dict(model.named_buffers())}.items()}
    gguf_path = work / "mini-kolibri.gguf"
    write_gguf(gguf_path, cfg, sd)
    bad = 0
    rng = np.random.default_rng(a.seed)
    for n in [int(x) for x in a.lengths.split(",")]:
        ids = rng.integers(0, cfg.vocab_size, n)
        ids_file = work / f"ids-{n}.txt"
        ids_file.write_text("\n".join(map(str, ids)))
        with torch.no_grad():
            want = model(torch.tensor(ids)[None]).logits[0].float().numpy()
        out = work / f"tona-{n}.bin"
        subprocess.run([a.tona_ref_dump, str(gguf_path), str(ids_file), str(out)], check=True, capture_output=True)
        got = read_dump(out)
        scale = max(np.abs(want).max(), 1.0)
        # Rounding to NVFP4 is discontinuous: a K or V value that float32 noise (about 1e-5 after a few layers)
        # moves over a rounding boundary changes that key for good, and a score that swaps a key at the top-k
        # border changes the attention. So the exact comparison holds below the selection thresholds; above them
        # the check is statistical
        diff = np.abs(want - got).max(axis=1)
        top1 = (want.argmax(1) == got.argmax(1)).mean()
        p50, p95 = np.percentile(diff, [50, 95])
        print(
            f"n={n}: |diff| median {p50:.1e}, p95 {p95:.1e}, max {diff.max():.1e} at position {diff.argmax()} (logit "
            f"range {np.abs(want).max():.2f}), positions above 1e-4: {(diff > 1e-4).sum()}, top-1 agreement {top1:.3f}"
        )
        bad += int(top1 < 0.99 or p50 > 1e-5 * scale or p95 > 2e-2 * scale)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
