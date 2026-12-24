#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Writes the mini model: the architecture and tensor names of the reference, random weights, a few layers and
experts. Tokenizer and chat template are copied byte for byte from the real model, the quant type of every tensor
role from its tensor directory. Same seed, same bytes. For host logic, determinism, stash and API tests, never for
speed or quality (docs/contribute/testing.md).

Usage: tools/make_mini_model.py --from-header data/mini-models/ID.header.gguf.xz [--out DIR] [--seed N]
           ID: coder (writes mini and mini-mtp, reads coder-mtp next to it), ornith, bolt, qwen4, inkling, ministral,
           kolibri (Bienenelfe); needs no big model
       tools/make_mini_model.py --export-header ID [--source MODEL.gguf]   writes data/mini-models/ID.header.gguf.xz
           ID: coder, coder-mtp, ornith, bolt, qwen4, inkling, ministral, kolibri; needs the model in work/models/
       tools/make_mini_model.py [--source TARGET.gguf] [--mtp-source MTP.gguf] [--out DIR] [--seed N]
       tools/make_mini_model.py --arch qwen35moe [--source ORNITH.gguf] [--out DIR] [--seed N]   (mini Ornith)
       tools/make_mini_model.py --arch nemotron_h_moe [--source BOLT.gguf] [--out DIR] [--seed N]   (mini Bolt)
Standard library only.
"""

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mini_model import (
    gguf_io,
    headers,
    inkling2,
    kolibri1,
    ministral3,
    nemotron_h,
    qwen35moe,
    shapes,
    synthetic_tokenizer,
    tensors,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "work", "models")
DEFAULT_SOURCE = os.path.join(MODELS, "coder-iq1_m", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")
DEFAULT_MTP = os.path.join(MODELS, "draft", "mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
DEFAULT_BOLT = os.path.join(MODELS, "nemotron-bolt-74b-a9b-24gb", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf")
DEFAULT_ORNITH = os.path.join(MODELS, "ornith-1.5-35b-a3b", "Ornith-1.5-35B-Q4_K_M.gguf")
DATA = os.path.join(ROOT, "data", "mini-models")
DEFAULT_QWEN4 = os.path.join(MODELS, "qwen4-35b-a3b", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
DEFAULT_INKLING = os.path.join(MODELS, "inkling-2-mini", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
DEFAULT_MINISTRAL = os.path.join(MODELS, "ministral-3-14b-instruct-2512-q4_k_m.gguf")
DEFAULT_KOLIBRI = os.path.join(MODELS, "kolibri-1.1", "Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf")
SOURCES = {"coder": DEFAULT_SOURCE, "coder-mtp": DEFAULT_MTP, "ornith": DEFAULT_ORNITH, "bolt": DEFAULT_BOLT,
           "qwen4": DEFAULT_QWEN4, "inkling": DEFAULT_INKLING, "ministral": DEFAULT_MINISTRAL,
           "kolibri": DEFAULT_KOLIBRI}  # fmt: skip
ARCH_OF_ID = {"coder": "qwen4exp", "ornith": "qwen35moe", "bolt": "nemotron_h_moe", "qwen4": "qwen4exp",
              "inkling": "inkling2_loop", "ministral": "mistral3", "kolibri": "kolibri1"}  # fmt: skip
# Qwen4's expert tensors are Q4_K, whose rows hold 256 values: the expert width is 256 (the Coder's mini has 128)
SYNTHETIC_TOKENIZER = set(SOURCES)  # every header carries a tokenizer of our own, not the publisher's
QWEN4_SHAPE = shapes.Shape(
    fused=True, n_used=8, expert_ff=256, shexp_ff=256, n_head=16, name="Mini Qwen4 (random weights)"
)
MTP_EXPERTS = 128  # differs from the target's 64 on purpose: the drafter has its own expert count


def build_kvs(source: list[gguf_io.KV], values: dict) -> list[gguf_io.KV]:
    missing = set(values) - {kv.key for kv in source}
    if missing:
        raise ValueError(f"keys missing in the source file: {sorted(missing)}")
    out = []
    for kv in source:
        if kv.key.startswith(shapes.DROPPED_PREFIXES):
            continue
        raw = gguf_io.encode_value(kv, values[kv.key]) if kv.key in values else kv.raw
        out.append(gguf_io.KV(kv.key, kv.vtype, kv.elem, raw))
    return out


# (tokens, padded size or None) while a compact test model is written: the vocabulary then has that many tokens
VOCAB: tuple[int, int | None] | None = None


def read_source(source: str) -> tuple[list[gguf_io.KV], list[gguf_io.SourceTensor]]:
    if source.endswith(headers.SUFFIX):
        kvs, src_tensors = headers.load_header(source)
        if VOCAB:
            kvs = synthetic_tokenizer.replace_tokenizer(kvs, VOCAB[0], VOCAB[1])
        return kvs, src_tensors
    kvs, src_tensors = gguf_io.read_header(source)
    if "-00001-of-0000" in source:  # split model: the PLE table lives in the later parts
        n = int(source.rsplit("-of-0000", 1)[1].split(".", maxsplit=1)[0])
        for part in range(2, n + 1):
            src_tensors += gguf_io.read_header(source.replace("-00001-of-", f"-0000{part}-of-"))[1]
    return kvs, src_tensors


def role_types_of(src_tensors: list[gguf_io.SourceTensor], f32: bool) -> dict[str, list[int]]:
    """Types per role; f32: every tensor F32, so that another engine has no activation quantization to differ in."""
    types = tensors.role_types(src_tensors)
    tensors.FAST_F32 = f32
    return {role: [0] for role in types} if f32 else types


def write_model(path: str, source: str, mtp: bool, shape: shapes.Shape, seed: int, f32: bool = False) -> None:
    kvs, src_tensors = read_source(source)
    types = role_types_of(src_tensors, f32)
    n_blocks = shape.n_layer + (1 if mtp else 0)
    if mtp:
        planned = tensors.mtp_tensors(shape, types, seed, shape.n_expert)
    else:
        planned = tensors.target_tensors(shape, types, seed)
    values = shapes.overrides(shape, n_blocks, mtp)
    recurrent = "qwen4exp.attention.recurrent_layers"  # the Qwen4 target carries it, the Coder's target does not
    if not any(kv.key == "general.description" for kv in kvs):
        values.pop("general.description", None)
    if not mtp and any(kv.key == recurrent for kv in kvs):
        values[recurrent] = [not shape.is_qsa(layer) for layer in range(shape.n_layer)]
    gguf_io.write_gguf(path, build_kvs(kvs, values), planned)


def write_ornith(path: str, source: str, shape: qwen35moe.Shape, seed: int, f32: bool = False) -> None:
    kvs, src_tensors = read_source(source)
    types = role_types_of(src_tensors, f32)
    gguf_io.write_gguf(path, build_kvs(kvs, qwen35moe.overrides(shape)), qwen35moe.model_tensors(shape, types, seed))


def write_bolt(path: str, source: str, shape: nemotron_h.Shape, seed: int, f32: bool = False) -> None:
    kvs, src_tensors = read_source(source)
    types = role_types_of(src_tensors, f32)
    gguf_io.write_gguf(path, build_kvs(kvs, nemotron_h.overrides(shape)), nemotron_h.model_tensors(shape, types, seed))


def write_simple(path: str, source: str, module, shape, seed: int, f32: bool = False) -> None:
    """The architectures that have one file and no drafter: Ministral 3, Bienenelfe, Inkling 2."""
    kvs, src_tensors = read_source(source)
    types = role_types_of(src_tensors, f32)
    gguf_io.write_gguf(path, build_kvs(kvs, module.overrides(shape)), module.model_tensors(shape, types, seed))


# model id -> folder, file name, module and shape of the architectures written by write_simple
SIMPLE = {
    "ministral": ("mini-ministral", "mini-ministral.gguf", ministral3, ministral3.Shape),
    # head_dim 128 as the real model: the CUDA kernels take no other (the default shape has 64). The 12 query heads stay
    # because the engine needs 12 for indexer routing; the K/V heads stay at 4.
    "kolibri": ("mini-bienenelfe", "mini-bienenelfe.gguf", kolibri1, lambda: kolibri1.Shape(head_dim=128)),
    "inkling": ("mini-inkling", "mini-inkling.gguf", inkling2, inkling2.Shape),
}


def export_header(model_id: str, source: str | None, out: str | None) -> int:
    if model_id not in SOURCES:
        print(f"unknown model {model_id}; one of: {', '.join(SOURCES)}", file=sys.stderr)
        return 2
    dest = os.path.join(out or DATA, model_id + headers.SUFFIX)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    kvs, src_tensors = read_source(source or SOURCES[model_id])
    if (
        model_id in SYNTHETIC_TOKENIZER
    ):  # the publisher's vocabulary is not ours to distribute (see data/mini-models/README.md)
        kvs = synthetic_tokenizer.replace_tokenizer(kvs)
    size = headers.export_header(kvs, src_tensors, dest)
    print(f"{dest}: {size} bytes")
    return 0


def header_id(path: str) -> str:
    name = os.path.basename(path)
    if not name.endswith(headers.SUFFIX) or name[: -len(headers.SUFFIX)] not in ARCH_OF_ID:
        raise SystemExit(f"{path}: expected one of {', '.join(i + headers.SUFFIX for i in ARCH_OF_ID)}")
    return name[: -len(headers.SUFFIX)]


def build_from_header(path: str, out: str | None, seed: int, f32: bool) -> int:
    """Builds the mini model of one header; the Coder also gets its MTP head from the header next to it."""
    model_id = header_id(path)
    sfx = "-f32" if f32 else ""
    if model_id in SIMPLE:
        folder, name, module, shape = SIMPLE[model_id]
        out = out or os.path.join(MODELS, folder)
        os.makedirs(out, exist_ok=True)
        write_simple(os.path.join(out, name[: -len(".gguf")] + sfx + ".gguf"), path, module, shape(), seed, f32)
    elif model_id == "qwen4":
        out = out or os.path.join(MODELS, "mini-qwen4")
        os.makedirs(out, exist_ok=True)
        write_model(os.path.join(out, f"mini-qwen4{sfx}.gguf"), path, False, QWEN4_SHAPE, seed, f32)
    elif model_id == "ornith":
        out = out or os.path.join(MODELS, "mini-ornith")
        os.makedirs(out, exist_ok=True)
        write_ornith(os.path.join(out, f"mini-ornith{sfx}.gguf"), path, qwen35moe.Shape(), seed, f32)
    elif model_id == "bolt":
        out = out or os.path.join(MODELS, "mini-bolt")
        os.makedirs(out, exist_ok=True)
        write_bolt(os.path.join(out, f"mini-bolt{sfx}.gguf"), path, nemotron_h.Shape(), seed, f32)
    elif f32:  # the Coder without its MTP head
        out = out or os.path.join(MODELS, "mini")
        os.makedirs(out, exist_ok=True)
        write_model(os.path.join(out, "mini-f32.gguf"), path, False, shapes.Shape(), seed, True)
    else:
        out = out or os.path.join(MODELS, "mini")
        mtp = os.path.join(os.path.dirname(path), "coder-mtp" + headers.SUFFIX)
        write_coder(out, path, mtp, seed)
    return 0


# model id -> (header id, shape): the Coder and Qwen4 with zero indexer keys. Every block scores exactly 0, so every
# selection is a tie and the answer shows which blocks a backend keeps (the lowest indexes, as the CPU reference)
TIES = {"coder-ties": ("coder", shapes.Shape()), "qwen4-ties": ("qwen4", QWEN4_SHAPE)}


def write_ties(model_id: str, header_dir: str, path: str, seed: int, f32: bool = False) -> None:
    base, shape = TIES[model_id]
    write_model(path, os.path.join(header_dir, base + headers.SUFFIX), False,
                dataclasses.replace(shape, idx_zero=True), seed, f32)  # fmt: skip


COMPACT_VOCAB = 512

# Test models of a few MB for the comparison with another engine: a vocabulary of 512 tokens, fewer layers, experts and
# heads. Per model id: the writer, the base shape and the fields that change.
_QSA = dict(n_layer=4, n_expert=16, n_used=4, expert_ff=64, shexp_ff=64, idx_top_k=16)  # 4 blocks of 4 cells
COMPACT = {
    "coder": ("model", shapes.Shape, _QSA),
    "qwen4": ("model", lambda: QWEN4_SHAPE, _QSA),
    "ornith": ("ornith", qwen35moe.Shape, dict(n_layer=4, n_head=4, n_expert=16, n_used=4, expert_ff=64, shexp_ff=64)),
    "bolt": ("bolt", nemotron_h.Shape, dict(experts=(8, 6, 10), used=(2, 2, 3), expert_ff=(64, 128, 64), shexp_ff=128)),
    "ministral": ("simple", ministral3.Shape, dict(n_layer=3)),
    "inkling": ("simple", inkling2.Shape, dict(n_expert=8, n_used=2, expert_ff=64)),
    "kolibri": ("simple", kolibri1.Shape, dict(n_expert=16, expert_ff=64, shexp_ff=64, dense_ff=128)),
}  # fmt: skip
COMPACT_PADDED = {"inkling": (COMPACT_VOCAB + 64, COMPACT_VOCAB)}


def write_compact(model_id: str, header: str, path: str, seed: int) -> None:
    """The F32 test model of one architecture with a small vocabulary, written next to path."""
    global VOCAB
    kind, base, change = COMPACT[model_id]
    padded, unpadded = COMPACT_PADDED.get(model_id, (COMPACT_VOCAB, None))
    shape = dataclasses.replace(base(), vocab=padded, **change)
    VOCAB = (padded, unpadded)
    try:
        if kind == "model":
            write_model(path, header, False, shape, seed, True)
        elif kind == "ornith":
            write_ornith(path, header, shape, seed, True)
        elif kind == "bolt":
            write_bolt(path, header, shape, seed, True)
        else:
            module = {"ministral": ministral3, "inkling": inkling2, "kolibri": kolibri1}[model_id]
            write_simple(path, header, module, shape, seed, True)
    finally:
        VOCAB = None


def write_coder(out: str, source: str, mtp_source: str, seed: int) -> None:
    os.makedirs(out, exist_ok=True)
    shape = shapes.Shape()
    write_model(os.path.join(out, "mini.gguf"), source, False, shape, seed)
    write_model(os.path.join(out, "mini-mtp.gguf"), mtp_source, True,
                dataclasses.replace(shape, n_expert=MTP_EXPERTS), seed)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", choices=("qwen4exp", "qwen35moe", "nemotron_h_moe"), default="qwen4exp")
    ap.add_argument("--source", default=None, help="header of the real model (default: the architecture's)")
    ap.add_argument("--mtp-source", default=DEFAULT_MTP)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--export-header", metavar="ID", help="write data/mini-models/ID.header.gguf.xz (--out: folder)")
    ap.add_argument("--from-header", metavar="FILE", help="build from a committed header instead of the big model")
    ap.add_argument(
        "--f32",
        action="store_true",
        help="F32 weights only (cross-checks against another engine, tools/llama_reference.py)",
    )
    a = ap.parse_args()
    if a.export_header:
        return export_header(a.export_header, a.source, a.out)
    if a.from_header:
        return build_from_header(a.from_header, a.out, a.seed, a.f32)
    if a.arch == "qwen35moe":
        out = a.out or os.path.join(MODELS, "mini-ornith")
        os.makedirs(out, exist_ok=True)
        write_ornith(os.path.join(out, "mini-ornith.gguf"), a.source or DEFAULT_ORNITH, qwen35moe.Shape(), a.seed)
        return 0
    if a.arch == "nemotron_h_moe":
        out = a.out or os.path.join(MODELS, "mini-bolt")
        os.makedirs(out, exist_ok=True)
        name = "mini-bolt-f32.gguf" if a.f32 else "mini-bolt.gguf"
        write_bolt(os.path.join(out, name), a.source or DEFAULT_BOLT, nemotron_h.Shape(), a.seed, a.f32)
        return 0
    write_coder(a.out or os.path.join(MODELS, "mini"), a.source or DEFAULT_SOURCE, a.mtp_source, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
