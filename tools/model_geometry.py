#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Reads the numbers the setup's planners take from our own model files: hyperparameters from the GGUF header and the
bytes of the tensors by use, summed from the tensor directory as the engine's plan() does. Prints a C++ data header
(installer/core/setup/<arch>_files.h) with the file name and a hash of the header region as the source of every
entry. Only headers are read, never the weights. Standard library only.

Usage: tools/model_geometry.py ARCH --out FILE ID=PATH[,mtp=PATH] [ID=PATH ...]
  (mtp= is the MTP head file of the Coder and Qwen 4 and the LiLiCorr drafter file of Bolt)
  ARCH: qwen4exp (the Coder and Qwen 4 files), nemotron_h (Bolt), kolibri1 (Kolibri)
For a file in shards PATH is the first shard; the others are found next to it.
"""

import argparse
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("gguf_info", Path(__file__).with_name("gguf_info.py"))
gi = importlib.util.module_from_spec(_spec)
sys.modules["gguf_info"] = gi
_spec.loader.exec_module(gi)

ALIGN = 32  # general.alignment of every file we ship; read_shard checks the key


def shard_paths(first: Path) -> list[Path]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(3))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def read_shard(path: Path) -> dict:
    """KV with whole arrays, tensors with bytes, and the sha256 of the header region (up to the data section)."""
    with open(path, "rb") as f:
        r = gi.Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        _version, n_tensors, n_kv = r.read("<I"), r.read("<Q"), r.read("<Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(r.read("<I"), max_array=1 << 20)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.read("<Q") for _ in range(r.read("<I"))]
            ttype, offset = r.read("<I"), r.read("<Q")
            t = {"name": name, "dims": dims, "type": ttype, "offset": offset}
            t["bytes"] = gi.tensor_bytes(t)
            if t["bytes"] is None:
                raise ValueError(f"{path}: tensor {name} has the unknown type {ttype}")
            tensors.append(t)
        align = int(kv.get("general.alignment", ALIGN))
        if align != ALIGN:
            raise ValueError(f"{path}: alignment {align}, expected {ALIGN}")
        end = (f.tell() + align - 1) // align * align
        f.seek(0)
        digest = hashlib.sha256(f.read(end)).hexdigest()
    return {"kv": kv, "tensors": tensors, "header_sha256": digest, "name": path.name}


def read_model(first: Path) -> dict:
    shards = [read_shard(p) for p in shard_paths(first)]
    kv = {}
    for s in shards:
        kv.update(s["kv"])
    return {
        "kv": kv,
        "tensors": [t for s in shards for t in s["tensors"]],
        "name": first.name,
        "sha256": hashlib.sha256("".join(s["header_sha256"] for s in shards).encode()).hexdigest(),
    }


def u32(kv: dict, key: str) -> int:
    return int(kv[key])


def ident(model_id: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "_", model_id)


def cpp_array(values) -> str:
    return "{" + ", ".join(str(int(v)) for v in values) + "}"


# qwen4exp


def vocab_of(kv: dict) -> int:
    t = kv["tokenizer.ggml.tokens"]
    return len(t) if isinstance(t, list) else int(t["len"])


def mtp_weight_bytes(mtp: dict | None) -> int:
    """The MTP head's bytes as q4_mtp_weight_bytes counts them: all but the embedding and the output matrix."""
    if not mtp:
        return 0
    return sum(t["bytes"] for t in mtp["tensors"] if t["name"] not in ("token_embd.weight", "output.weight"))


def qwen4exp_entry(model_id: str, m: dict, mtp: dict | None) -> str:
    kv, p = m["kv"], "qwen4exp."
    ratios = [int(x) for x in kv[p + "attention.compress_ratios"]]
    idx_block = max(ratios)
    emb = ple = experts = dense = dense_hc = 0
    lm_head = ple_row = 0
    for t in m["tensors"]:
        n, b = t["name"], t["bytes"]
        if n == "token_embd.weight":
            emb += b
        elif n == "per_layer_token_embd.weight":
            ple += b
            ple_row = b // t["dims"][1]
        elif "_exps." in n:
            experts += b
        else:
            dense += b
            if "hc_" in n:
                dense_hc += b
        if n == "output.weight":
            lm_head = b
    n_layer, n_expert = u32(kv, p + "block_count"), u32(kv, p + "expert_count")
    expert_bytes = experts // (n_layer * n_expert)
    mtp_bytes = mtp_weight_bytes(mtp)
    ple_heads = u32(kv, p + "ple.heads_per_ngram") * (u32(kv, p + "ple.ngram_size") - 1)
    fields = [
        n_layer,
        u32(kv, p + "embedding_length"),
        vocab_of(kv),
        u32(kv, p + "full_attention_interval"),
        u32(kv, p + "hyper_connection.count"),
        u32(kv, p + "hyper_connection.low_rank"),
        u32(kv, p + "ssm.group_count"),
        u32(kv, p + "ssm.time_step_rank"),
        u32(kv, p + "ssm.state_size"),
        u32(kv, p + "ssm.conv_kernel"),
        u32(kv, p + "attention.head_count"),
        u32(kv, p + "attention.head_count_kv"),
        u32(kv, p + "attention.key_length"),
        u32(kv, p + "rope.dimension_count"),
        u32(kv, p + "attention.indexer.head_count"),
        u32(kv, p + "attention.indexer.key_length"),
        u32(kv, p + "attention.indexer.top_k"),
        idx_block,
        n_expert,
        u32(kv, p + "expert_used_count"),
        u32(kv, p + "expert_feed_forward_length"),
        u32(kv, p + "expert_shared_feed_forward_length"),
        ple_heads,
        u32(kv, p + "embedding_length_per_layer_input"),
        u32(kv, p + "ple.ngram_size"),
        u32(kv, p + "ple.conv_kernel"),
        dense,
        emb,
        experts,
        expert_bytes,
        lm_head,
        dense_hc,
        ple,
        ple_row,
        mtp_bytes,
    ]
    return (
        f'    {{"{model_id}", "{m["name"]}", "{m["sha256"]}", "{mtp["name"] if mtp else ""}",\n'
        f'     "{mtp["sha256"] if mtp else ""}",\n'
        f"     {', '.join(str(int(v)) + ('u' if i < 26 else 'ull') for i, v in enumerate(fields))}}},\n"
    )


QWEN4EXP_FIELDS = [
    "n_layer",
    "d",
    "vocab",
    "full_attn_interval",
    "n_hc",
    "hc_rank",
    "dn_k_heads",
    "dn_v_heads",
    "dn_head_dim",
    "dn_conv",
    "n_head",
    "n_head_kv",
    "head_dim",
    "rope_dims",
    "idx_heads",
    "idx_dim",
    "idx_top_k",
    "idx_block",
    "n_expert",
    "n_expert_used",
    "expert_ff",
    "shexp_ff",
    "ple_heads",
    "ple_dim",
    "ple_ngram",
    "ple_conv",
]
QWEN4EXP_BYTES = [
    "dense",
    "embedding",
    "experts",
    "expert_bytes",
    "dense_lm_head",
    "dense_hc",
    "ple_table",
    "ple_row_bytes",
    "mtp_bytes",
]

HEADERS = {
    "qwen4exp": ("Q4File", QWEN4EXP_FIELDS, QWEN4EXP_BYTES, qwen4exp_entry),
}


# Bolt (arch nemotron_h_moe)


def layer_array(kv: dict, key: str, n: int) -> list[int]:
    v = kv[key]
    out = [int(x) for x in v] if isinstance(v, list) else [int(v)] * n
    if len(out) != n:
        raise ValueError(f"{key}: {len(out)} values for {n} blocks")
    return out


def cpp_arrays(prefix: str, arrays: dict[str, list[int]], ctype: str = "uint32_t") -> str:
    return "".join(
        f"inline constexpr {ctype} {prefix}_{name}[] = {cpp_array(vals)};\n" for name, vals in arrays.items()
    )


def tensor_sums(m: dict) -> tuple[int, int, int, int]:
    """Bytes of the embedding, the experts, the rest and the output matrix, as plan() sums them."""
    emb = experts = dense = lm_head = 0
    for t in m["tensors"]:
        if t["name"] == "token_embd.weight":
            emb += t["bytes"]
        elif "_exps." in t["name"]:
            experts += t["bytes"]
        else:
            dense += t["bytes"]
        if t["name"] == "output.weight":
            lm_head = t["bytes"]
    return emb, experts, dense, lm_head


def drafter_terms(mtp: dict | None) -> tuple[int, int, int]:
    """Taps, embedding width and tensor bytes of the LiLiCorr drafter, zeros without one."""
    if not mtp:
        return 0, 0, 0
    kv = mtp["kv"]
    return len(kv["dflash.target_layers"]), u32(kv, "dflash.embedding_length"), sum(t["bytes"] for t in mtp["tensors"])


def drafter_ring_terms(mtp: dict | None) -> list[int]:
    """Layers, KV heads, head width, window and block size of the drafter: what its ring per conversation holds."""
    if not mtp:
        return [0] * 5
    kv = mtp["kv"]
    return [
        u32(kv, "dflash.block_count"),
        u32(kv, "dflash.attention.head_count_kv"),
        u32(kv, "dflash.attention.key_length"),
        int(kv.get("dflash.attention.sliding_window", 0)),
        u32(kv, "dflash.block_size"),
    ]


def nemotron_entry(model_id: str, m: dict, mtp: dict | None) -> tuple[str, str]:
    kv, p = m["kv"], "nemotron_h_moe."
    n = u32(kv, p + "block_count")
    by_name = {t["name"]: t for t in m["tensors"]}
    n_kv = layer_array(kv, p + "attention.head_count_kv", n)
    ff = layer_array(kv, p + "feed_forward_length", n)
    eff = layer_array(kv, p + "expert_feed_forward_length", n)
    used = layer_array(kv, p + "expert_used_count", n)
    kind = [1 if n_kv[i] > 0 else 2 if ff[i] > 0 else 0 for i in range(n)]
    n_expert, up, down, e_ff, e_used, kvs = [], [], [], [], [], []
    for i in range(n):
        s = f"blk.{i}."
        if kind[i] == 2:
            n_expert.append(by_name[s + "ffn_gate_inp.weight"]["dims"][1])
            up.append(by_name[s + "ffn_up_exps.weight"]["bytes"])
            down.append(by_name[s + "ffn_down_exps.weight"]["bytes"])
        else:
            n_expert.append(0), up.append(0), down.append(0)
        e_ff.append(eff[i] if kind[i] == 2 else 0)
        e_used.append(used[i] if kind[i] == 2 else 0)
        kvs.append(n_kv[i] if kind[i] == 1 else 0)
    emb, experts, dense, lm_head = tensor_sums(m)
    total_experts = sum(n_expert)
    per_token = sum((up[i] + down[i]) // n_expert[i] * e_used[i] for i in range(n) if kind[i] == 2)
    pre = f"kBolt_{ident(model_id)}"
    arrays = cpp_arrays(pre, {"kind": kind, "n_kv": kvs, "n_expert": n_expert, "n_used": e_used, "expert_ff": e_ff})
    arrays += cpp_arrays(pre, {"up_bytes": up, "down_bytes": down}, "uint64_t")
    scal = [
        n,
        u32(kv, p + "embedding_length"),
        u32(kv, p + "vocab_size"),
        u32(kv, p + "attention.head_count"),
        u32(kv, p + "attention.key_length"),
        u32(kv, p + "ssm.inner_size"),
        u32(kv, p + "ssm.time_step_rank"),
        u32(kv, p + "ssm.state_size"),
        u32(kv, p + "ssm.group_count"),
        u32(kv, p + "ssm.conv_kernel"),
        int(kv.get(p + "moe_latent_size", 0)),
        u32(kv, p + "expert_shared_feed_forward_length"),
        u32(kv, p + "expert_count"),
        *drafter_terms(mtp)[:2],
        *drafter_ring_terms(mtp),
    ]
    drafter = drafter_terms(mtp)[2]
    w = [dense, emb, experts, experts // max(total_experts, 1), lm_head, per_token, drafter]
    row = (
        f'    {{"{model_id}", "{m["name"]}", "{m["sha256"]}",\n'
        f"     {cpp_array(scal)},\n     {cpp_array(w)},\n"
        f"     {pre}_kind, {pre}_n_kv, {pre}_n_expert, {pre}_n_used, {pre}_expert_ff, {pre}_up_bytes, "
        f"{pre}_down_bytes}},\n"
    )
    return arrays, row


# kolibri1


def kolibri_entry(model_id: str, m: dict, mtp: dict | None) -> tuple[str, str]:
    kv, p = m["kv"], "kolibri1."
    n = u32(kv, p + "block_count")
    n_dense = u32(kv, p + "leading_dense_block_count")
    n_exp = u32(kv, p + "expert_count")
    emb, experts, dense, lm_head = tensor_sums(m)
    n_moe = n - n_dense
    exp_bytes = experts // (n_moe * n_exp)
    swa = [int(bool(x)) for x in kv[p + "attention.sliding_window_pattern"]]
    idx = [int(bool(x)) for x in kv[p + "attention.indexer.types"]]
    src = [int(x) for x in kv[p + "attention.kv_source_map"]]
    scal = [
        n,
        u32(kv, p + "embedding_length"),
        vocab_of(kv),
        u32(kv, p + "attention.head_count"),
        u32(kv, p + "attention.head_count_kv"),
        u32(kv, p + "attention.key_length"),
        u32(kv, p + "attention.sliding_window"),
        n_dense,
        u32(kv, p + "feed_forward_length"),
        n_exp,
        u32(kv, p + "expert_used_count"),
        u32(kv, p + "expert_feed_forward_length"),
        u32(kv, p + "expert_shared_feed_forward_length"),
        u32(kv, p + "attention.indexer.top_k"),
        u32(kv, p + "attention.indexer.candidate_block_size"),
        u32(kv, p + "attention.indexer.candidate_top_k_blocks"),
    ]
    w = [dense, emb, experts, exp_bytes, lm_head, exp_bytes * u32(kv, p + "expert_used_count") * n_moe]
    pre = f"kKolibri_{ident(model_id)}"
    arrays = cpp_arrays(pre, {"is_window": swa, "is_pool_source": idx, "kv_source": src})
    row = (
        f'    {{"{model_id}", "{m["name"]}", "{m["sha256"]}",\n'
        f"     {cpp_array(scal)},\n     {cpp_array(w)},\n"
        f"     {pre}_is_window, {pre}_is_pool_source, {pre}_kv_source}},\n"
    )
    return arrays, row


ARRAY_STRUCTS = {
    "nemotron_h": (
        "BoltFile",
        [
            "n_layer",
            "d",
            "vocab",
            "n_head",
            "head_dim",
            "ssm_inner",
            "ssm_heads",
            "ssm_state",
            "ssm_groups",
            "ssm_conv",
            "latent",
            "shexp_ff",
            "n_expert_max",
            "drafter_taps",
            "drafter_d",
            "drafter_layers",
            "drafter_n_kv",
            "drafter_head_dim",
            "drafter_swa",
            "drafter_block",
        ],
        ["dense", "embedding", "experts", "expert_bytes", "dense_lm_head", "experts_per_token", "drafter_tensors"],
        ["kind", "n_kv", "n_expert", "n_used", "expert_ff"],
        ["up_bytes", "down_bytes"],
        nemotron_entry,
    ),
    "kolibri1": (
        "KolibriFile",
        [
            "n_layer",
            "d",
            "vocab",
            "n_head",
            "n_head_kv",
            "head_dim",
            "window",
            "n_dense",
            "dense_ff",
            "n_expert",
            "n_expert_used",
            "expert_ff",
            "shexp_ff",
            "index_topk",
            "pool_block",
            "pool_blocks",
        ],
        ["dense", "embedding", "experts", "expert_bytes", "dense_lm_head", "experts_per_token"],
        ["is_window", "is_pool_source", "kv_source"],
        [],
        kolibri_entry,
    ),
}


def render_arrays(arch: str, entries: list[tuple[str, str]]) -> str:
    name, u32s, u64s, parr32, parr64, _ = ARRAY_STRUCTS[arch]
    ptrs = "".join(f"    const uint32_t* {n};\n" for n in parr32) + "".join(
        f"    const uint64_t* {n};\n" for n in parr64
    )
    return (
        header_comment(arch)
        + "#pragma once\n\n#include <cstdint>\n\nnamespace tona::install {\n\n"
        + "".join(a for a, _ in entries)
        + f"\nstruct {name} {{\n    const char* id;\n    const char* file;\n    const char* sha256;\n"
        f"    uint32_t u[{len(u32s)}];  // {' '.join(u32s)}\n"
        f"    uint64_t w[{len(u64s)}];  // {' '.join(u64s)}\n{ptrs}}};\n\n"
        f"inline constexpr {name} k{name}s[] = {{\n" + "".join(r for _, r in entries) + "};\n\n"
        "}  // namespace tona::install\n"
    )


def header_comment(arch: str) -> str:
    return (
        "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n"
        f"// Generated by tools/model_geometry.py {arch}: what the setup's planners take from the shipped files\n"
        "// (hyperparameters from the GGUF header, tensor bytes by use as the engine's plan() sums them, one entry\n"
        "// per block where the planner walks the blocks). `sha256` hashes the header region of every shard, so a\n"
        "// changed file shows. Do not edit by hand.\n"
    )


def render(arch: str, entries: list[str]) -> str:
    struct_name, u32s, u64s, _ = HEADERS[arch]
    members = "\n".join(f"    uint32_t {n};" for n in u32s) + "\n" + "\n".join(f"    uint64_t {n};" for n in u64s)
    return (
        header_comment(arch) + "#pragma once\n\n#include <cstdint>\n\nnamespace tona::install {\n\n"
        f"struct {struct_name} {{\n"
        "    const char* id;\n    const char* file;\n    const char* sha256;\n"
        "    const char* mtp_file;\n    const char* mtp_sha256;\n"
        f"{members}\n}};\n\n"
        f"inline constexpr {struct_name} k{struct_name}s[] = {{\n" + "".join(entries) + "};\n\n"
        "}  // namespace tona::install\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arch", choices=sorted(set(HEADERS) | set(ARRAY_STRUCTS)))
    ap.add_argument("--out", required=True)
    ap.add_argument("models", nargs="+", help="ID=PATH[,mtp=PATH]")
    a = ap.parse_args()
    entries = []
    for spec in a.models:
        ident, _, rest = spec.partition("=")
        parts = rest.split(",mtp=")
        model = read_model(Path(parts[0]))
        mtp = read_model(Path(parts[1])) if len(parts) > 1 else None
        if a.arch in ARRAY_STRUCTS:
            entries.append(ARRAY_STRUCTS[a.arch][5](ident, model, mtp))
        else:
            entries.append(HEADERS[a.arch][3](ident, model, mtp))
    Path(a.out).write_text(render_arrays(a.arch, entries) if a.arch in ARRAY_STRUCTS else render(a.arch, entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
