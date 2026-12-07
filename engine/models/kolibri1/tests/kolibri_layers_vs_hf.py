#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Real Kolibri weights: single layers of Transformers against the CPU reference, on the reference's own hidden states.

Usage: engine/tests/kolibri_layers_vs_hf.py MODEL.gguf IDS.txt TRACE.bin [--layers 0,2,4,9]
TRACE.bin comes from `tona-ref-dump MODEL.gguf IDS.txt OUT.bin TRACE.bin` (the residual after every layer, per
position). Each chosen layer is built from the GGUF tensors (dequantized by gguf-py, independent of Tona's code),
fed the trace's input of that layer for the whole sequence, and its output is compared with the trace's output.
Layers that read the K/V of an earlier layer (9, 14, ...) need that layer in the list before them. The full model
never exists in memory: one layer at a time. Development tool: needs torch, transformers 5.24.x (the pin of
research/77), numpy and gguf.
"""

import argparse
import sys

import gguf
import numpy as np
import torch
from transformers import Kolibri1_1Config
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.kolibri1_1 import modeling_kolibri1_1 as M


class Weights:
    def __init__(self, path):
        self.reader = gguf.GGUFReader(path)
        self.by_name = {t.name: t for t in self.reader.tensors}

    def get(self, name):
        t = self.by_name[name]
        return torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(t.data, t.tensor_type))).float()

    def has(self, name):
        return name in self.by_name


def load_layer(layer, w, i):
    """Fill a decoder layer of the real config from the blk.i tensors (names of the GGUF writer of the repository)."""
    g = f"blk.{i}."
    sd = {
        "input_layernorm.weight": w.get(g + "attn_norm.weight"),
        "post_self_attn_layernorm.weight": w.get(g + "post_attention_norm.weight"),
        "post_attention_layernorm.weight": w.get(g + "ffn_norm.weight"),
        "post_mlp_layernorm.weight": w.get(g + "post_ffw_norm.weight"),
        "self_attn.q_proj.weight": w.get(g + "attn_q.weight"),
        "self_attn.o_proj.weight": w.get(g + "attn_output.weight"),
        "self_attn.q_norm.weight": w.get(g + "attn_q_norm.weight"),
    }
    if w.has(g + "attn_k.weight"):
        sd["self_attn.k_proj.weight"] = w.get(g + "attn_k.weight")
        sd["self_attn.v_proj.weight"] = w.get(g + "attn_v.weight")
        sd["self_attn.k_norm.weight"] = w.get(g + "attn_k_norm.weight")
    if w.has(g + "ffn_gate.weight"):
        for hf, name in {"gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}.items():
            sd[f"mlp.{hf}.weight"] = w.get(g + name + ".weight")
    else:
        sd["mlp.experts.gate_up_proj"] = torch.cat(
            [w.get(g + "ffn_gate_exps.weight"), w.get(g + "ffn_up_exps.weight")], 1
        )
        sd["mlp.experts.down_proj"] = w.get(g + "ffn_down_exps.weight")
        sd["mlp.gate.weight"] = w.get(g + "ffn_gate_inp.weight")
        sd["mlp.gate.e_score_correction_bias"] = w.get(g + "exp_probs_b.bias")
        for hf, name in {
            "gate_proj": "ffn_gate_shexp",
            "up_proj": "ffn_up_shexp",
            "down_proj": "ffn_down_shexp",
        }.items():
            sd[f"mlp.shared_experts.{hf}.weight"] = w.get(g + name + ".weight")
    layer.to_empty(device="cpu")
    missing = layer.load_state_dict(sd, strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        raise SystemExit(f"layer {i}: missing {missing.missing_keys}, unexpected {missing.unexpected_keys}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ids")
    ap.add_argument("trace")
    ap.add_argument("--layers", default="0,2,4,9")
    a = ap.parse_args()
    with open(a.ids) as f:
        ids = [int(x) for x in f.read().split()]
    cfg = Kolibri1_1Config()
    t, nl, d = len(ids), cfg.num_hidden_layers, cfg.hidden_size
    trace = np.fromfile(a.trace, dtype=np.float32).reshape(t, nl, d)
    w = Weights(a.model)
    emb = torch.from_numpy(
        np.ascontiguousarray(
            gguf.quants.dequantize(w.by_name["token_embd.weight"].data, w.by_name["token_embd.weight"].tensor_type)
        )
    )[ids].float()
    with torch.device("meta"):
        model = M.Kolibri1_1ForCausalLM(cfg)
    rotary = M.Kolibri1_1RotaryEmbedding(cfg)
    pos = torch.arange(t)[None]
    shared = M.KVSharingDict()
    bad = 0
    pool = None
    for i in [int(x) for x in a.layers.split(",")]:
        layer = model.model.layers[i]
        load_layer(layer, w, i)
        x = emb[None] if i == 0 else torch.from_numpy(trace[:, i - 1, :])[None]
        kw = {"config": cfg, "inputs_embeds": x, "attention_mask": None, "cache": None, "position_ids": pos}
        mask = (
            create_causal_mask(**kw, allow_is_causal_skip=False)
            if cfg.layer_types[i] == "indexed_attention"
            else create_sliding_window_causal_mask(**kw)
        )
        with torch.no_grad():
            y, pool = layer(
                x,
                attention_mask=mask,
                position_ids=pos,
                cache=None,
                use_cache=False,
                position_embeddings=rotary(x, pos),
                shared_kv_states=shared,
                index_pool=None if i in cfg.index_layers else pool,
            )
        want = torch.from_numpy(trace[:, i, :])
        diff = (y[0] - want).abs()
        scale = want.abs().max().item()
        rel = diff.max().item() / scale
        kind = "dense" if i in cfg.mlp_only_layers else "MoE"
        print(
            f"layer {i} ({cfg.layer_types[i]}, {kind}): max |diff| {diff.max():.2e} "
            f"of {scale:.2f} (relative {rel:.1e}), median {diff.median():.1e}"
        )
        per_pos = diff.max(dim=1).values
        print("  max |diff| per position:", " ".join(f"{v:.0e}" for v in per_pos.tolist()))
        bad += int(rel > 1e-3)
        layer.to("meta")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
