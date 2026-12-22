#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The CPU reference against an implementation outside this repository: llama.cpp (pinned build b12828, CPU only).

The mini models (tools/make_mini_model.py --f32: F32 weights, so that neither engine quantizes activations) run a fixed
token sequence, teacher-forced. `record` stores the five largest logits of the last positions from llama.cpp in
data/mini-models/expected/llama.json; `compare` runs tona-ref on the same sequence and checks them. The expected file
holds values of another program: a difference above the tolerance is a finding about our reference, never a reason to
edit the file. Record again only when the generator or the llama.cpp pin changes, in a reviewed pull request.

Usage: tools/llama_reference.py compare [--build DIR] [--models DIR] [--only ID,...]      DIR holds tona-ref
       tools/llama_reference.py record  --llama-dump PATH [--build DIR] [--models DIR]    PATH: llama-logits-dump
                                        (tools/llama_logits_dump.cpp built against the pinned llama.cpp)
Tolerance (per logit, relative to the largest |logit| of the row): TOL_FACTOR * u * sqrt(N * K) with u = 2^-24 the F32
unit roundoff. A dot product of K terms in F32 has a typical error of sqrt(K) * u (random walk of the roundings; the
worst case K * u is not reached with random-sign terms), N sequential matrix products add in quadrature, and the two
engines round differently, so the difference of two runs carries the same order; TOL_FACTOR = 8 covers the activation
functions, softmax and normalizations of each layer (a few ulp each) and the sqrt(2) of a difference. N and K come
from the shape of each mini model. Standard library only.
"""

import argparse
import array
import dataclasses
import json
import math
import os
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_mini_model
import mini_token_check

EXPECTED = os.path.join(make_mini_model.DATA, "expected", "llama.json")
IDS = {"seed": 7, "count": 176, "low": 1000, "high": 30000}  # 176 > 8 + 128 + 16: the sparse layers select
LAST = 24
TOP = 5
U = 2.0**-24
TOL_FACTOR = 8
# model id -> (sequential matrix products of one token, longest dot product): layers visited times the products of
# one layer (attention q, k, v, o, the router, two expert or FFN inputs, one output, the shared expert) plus the head
# llama.cpp b12828 refuses the Bienenelfe mini (tensor `blk.0.ffn_gate_inp.weight` of the two leading dense layers, and
# `blk.9.attn_k.weight` of the layer that shares the K/V of layer 4): no outside reference exists for it
UNPROVEN = {"kolibri": "llama.cpp b12828 cannot load the dense layers and the shared K/V layer"}
SHAPE = {
    "coder": (12 * 10 + 2, 768), "qwen4": (12 * 10 + 2, 768), "ornith": (8 * 10 + 2, 512), "bolt": (8 * 8 + 2, 512),
    "inkling": (18 * 10 + 2, 512), "ministral": (6 * 7 + 2, 512), "kolibri": (10 * 10 + 2, 768),
}  # fmt: skip
FOLDER = {"coder": "mini", "ornith": "mini-ornith", "bolt": "mini-bolt", "qwen4": "mini-qwen4",
          "inkling": "mini-inkling", "ministral": "mini-ministral", "kolibri": "mini-bienenelfe"}  # fmt: skip


def tolerance(model_id: str) -> float:
    n, k = SHAPE[model_id]
    return TOL_FACTOR * U * math.sqrt(n * k)


def token_ids() -> list[int]:
    """A fixed pseudo-random sequence of ordinary tokens (no special tokens in any of the vocabularies)."""
    state, out = IDS["seed"], []
    for _ in range(IDS["count"]):
        state = (state * 1103515245 + 12345) % (1 << 31)
        out.append(IDS["low"] + state % (IDS["high"] - IDS["low"]))
    return out


def read_dump(path: str) -> dict[int, array.array]:
    """Position -> logits row of a dump (tona-logits-dump format)."""
    rows = {}
    with open(path, "rb") as f:
        vocab, count = struct.unpack("<II", f.read(8))
        for _ in range(count):
            index = struct.unpack("<i", f.read(4))[0]
            row = array.array("f")
            row.frombytes(f.read(4 * vocab))
            rows[index] = row
    return rows


def top_k(row: array.array, k: int) -> list[tuple[int, float]]:
    work, best = array.array("f", row), []
    for _ in range(k):
        i = work.index(max(work))
        best.append((i, row[i]))
        work[i] = -math.inf
    return best


# The two QSA models (Coder, Qwen4) with the block selection of the indexer off: llama.cpp and our reference choose
# differently between blocks whose scores are exactly equal (ReLU scores of 0, a tie at 0 in the mini shape), and
# with 176 positions the selection of 16 blocks begins at position 68. See docs/contribute/testing.md.
NO_SELECTION = {"coder", "qwen4"}
TOP_K_OFF = 1024


def f32_model(model_id: str, models: str) -> str:
    header = os.path.join(make_mini_model.DATA, model_id + ".header.gguf.xz")
    out = os.path.join(models, FOLDER[model_id] + "-f32")
    if model_id in NO_SELECTION:
        path = os.path.join(out, FOLDER[model_id] + "-f32-nosel.gguf")
        if not mini_token_check.up_to_date(path, header):
            os.makedirs(out, exist_ok=True)
            base = make_mini_model.QWEN4_SHAPE if model_id == "qwen4" else make_mini_model.shapes.Shape()
            shape = dataclasses.replace(base, idx_top_k=TOP_K_OFF)
            make_mini_model.write_model(path, header, False, shape, mini_token_check.SEED, True)
        return path
    path = os.path.join(out, FOLDER[model_id] + "-f32.gguf")
    if not mini_token_check.up_to_date(path, header):
        make_mini_model.build_from_header(header, out, mini_token_check.SEED, True)
    return path


def run_tona(build: str, model: str, ids_file: str, out: str) -> None:
    exe = os.path.join(build, "tona-ref.exe" if os.name == "nt" else "tona-ref")
    cmd = [exe, model, "-", "--ids", ids_file, "--last", str(LAST), "--logits-out", out]
    r = subprocess.run(cmd, capture_output=True, env=dict(os.environ, TONA_DETERMINISTIC="1"), check=False)
    if r.returncode:
        raise SystemExit(f"tona-ref failed ({r.returncode}) on {model}:\n{r.stderr.decode(errors='replace')[-1500:]}")


def llama_copy(model: str) -> str:
    """llama.cpp b12828 does not know the pre-tokenizer name `qwen4`; the logits of teacher-forced ids do not depend on
    it, so a copy with the same-length name `qwen2` is loaded instead. Other models load as they are."""
    marker = b"tokenizer.ggml.pre" + struct.pack("<IQ", 8, 5)
    with open(model, "rb") as f:
        head = f.read(1 << 26)
    at = head.find(marker + b"qwen4")
    if at < 0:
        return model
    copy = model[: -len(".gguf")] + "-llama.gguf"
    shutil.copyfile(model, copy)
    with open(copy, "r+b") as f:
        f.seek(at + len(marker))
        f.write(b"qwen2")
    return copy


def run_llama(dump: str, model: str, ids_file: str, out: str) -> None:
    model = llama_copy(model)
    # No GPU: the build links the HIP backend, so every device is hidden as well as the CPU mode selected
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    cmd = [dump, model, ids_file, out, "--last", str(LAST), "--mode", "cpu", "--threads", "4", "--kv-f32", "--no-flash"]
    r = subprocess.run(cmd, capture_output=True, env=env, check=False)
    if r.returncode:
        raise SystemExit(
            f"llama-logits-dump failed ({r.returncode}) on {model}:\n{r.stderr.decode(errors='replace')[-1500:]}"
        )


def judge(model_id: str, want: dict, rows: dict[int, array.array]) -> tuple[list[str], float]:
    """Differences between the expected top logits and ours; the worst relative deviation."""
    tol, worst, found = tolerance(model_id), 0.0, []
    for pos_s, expect in want["top"].items():
        row = rows[int(pos_s)]
        scale = max(abs(v) for _, v in expect)  # the largest logits of the row, from the expected file
        for token, value in expect:
            dev = abs(row[token] - value) / scale
            worst = max(worst, dev)
            if dev > tol:
                found.append(f"{model_id} position {pos_s} token {token}: ours {row[token]:.6f}, "
                             f"llama.cpp {value:.6f}, relative {dev:.2e} > {tol:.2e}")  # fmt: skip
        ours = row.index(max(row))
        margin = (expect[0][1] - expect[1][1]) / scale
        if ours != expect[0][0] and margin > 2 * tol:
            found.append(f"{model_id} position {pos_s}: top-1 {ours}, llama.cpp {expect[0][0]} (margin {margin:.2e})")
    return found, worst


def record(a, ids: list[str], ids_file: str, out: str) -> int:
    if not a.llama_dump:
        raise SystemExit("record needs --llama-dump PATH")
    data = {"llama_cpp": "b12828", "ids": IDS, "last": LAST, "models": {}}
    for model_id in [m for m in ids if m not in UNPROVEN]:
        run_llama(a.llama_dump, f32_model(model_id, a.models), ids_file, out)
        rows = read_dump(out)
        top = {str(i): [[t, round(v, 6)] for t, v in top_k(r, TOP)] for i, r in rows.items()}
        data["models"][model_id] = {"top": top}
        print(f"recorded {model_id}")
    os.makedirs(os.path.dirname(EXPECTED), exist_ok=True)
    with open(EXPECTED, "w") as f:
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")
    return 0


def compare(a, ids: list[str], ids_file: str, out: str) -> int:
    with open(EXPECTED) as f:
        expected = json.load(f)
    bad = 0
    for model_id in ids:
        if model_id in UNPROVEN:
            print(f"{model_id}: unproven ({UNPROVEN[model_id]})")
            continue
        run_tona(a.build, f32_model(model_id, a.models), ids_file, out)
        found, worst = judge(model_id, expected["models"][model_id], read_dump(out))
        state = "FAILED" if found else "ok"
        print(f"{model_id}: {state} (worst relative deviation {worst:.2e}, tolerance {tolerance(model_id):.2e})")
        for line in found[:5]:
            print("DIFFERS:", line)
        bad += bool(found)
    print("llama.cpp reference check:", "FAILED" if bad else "identical within the tolerance")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("compare", "record"))
    ap.add_argument("--build", default=os.path.join(make_mini_model.ROOT, "work", "build", "cpu"))
    ap.add_argument("--models", default=make_mini_model.MODELS)
    ap.add_argument("--only", default=",".join(SHAPE))
    ap.add_argument("--llama-dump", default=None)
    a = ap.parse_args()
    ids_file = os.path.join(a.models, "llama-reference-ids.txt")
    os.makedirs(a.models, exist_ok=True)
    with open(ids_file, "w") as f:
        f.write(" ".join(map(str, token_ids())))
    ids = [m for m in a.only.split(",") if m in SHAPE]
    out = os.path.join(a.models, "llama-reference.bin")
    return (record if a.mode == "record" else compare)(a, ids, ids_file, out)


if __name__ == "__main__":
    sys.exit(main())
