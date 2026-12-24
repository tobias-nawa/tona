#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Arm C of the recall comparison: a static word vector table, no neural network pass (#1637).

A static-embedding model is a lookup table (token id to vector). A section and a request each become an
IDF-weighted mean of their token vectors, the common direction is removed (session mean, then the first
`components` principal components of the section vectors; Mu and Viswanath 2018, Arora et al. 2017), and they are
compared by cosine. Mode "bestmatch" is a soft word match: every request token takes its best cosine over the
section tokens and the IDF-weighted mean of those is the score.

Offline measurement code. It needs numpy and the `tokenizers` package (measurement venv only, not a product
dependency). Safetensors files are parsed here without the safetensors package.

Candidates (license facts read from the model cards, see `prepare`):
    minishlab/potion-multilingual-128M                       MIT, 101 languages, 500353 x 256 F32, 512 MB
    sentence-transformers/static-similarity-mrl-multilingual-v1  Apache-2.0, 51 languages, 105879 x 1024, 434 MB

Run on the free machine (venv has tokenizers and numpy; repo root as working directory):

    PY=work/tmp/recall-venv/bin/python
    S=tools/compaction/recall_static.py
    $PY $S prepare --repo minishlab/potion-multilingual-128M --out work/tmp/recall-static/potion
    $PY $S prepare --repo sentence-transformers/static-similarity-mrl-multilingual-v1 \\
        --out work/tmp/recall-static/mrl
    $PY $S int8 --table-dir work/tmp/recall-static/potion \\
        --out work/tmp/recall-static/potion/table.int8.npz
    $PY $S size --table-dir work/tmp/recall-static/potion
    $PY $S demo --table-dir work/tmp/recall-static/potion

The harness uses StaticEmbedder(table_dir, mode="mean"|"bestmatch", components=1, idf=True,
table="auto"|"float"|"int8").
"""

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DTYPES = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}
INT8_NAME = "table.int8.npz"
SUBDIR = "0_StaticEmbedding"
FILES = ("model.safetensors", "tokenizer.json")
OPEN_LICENSES = ("mit", "apache-2.0")
CUTS = (50_000, 100_000, 200_000)
MAX_TOKENS = 2048  # a section is about 300 to 600 tokens; this bounds the soft match matrix


def read_header(path):
    with open(path, "rb") as f:
        (n,) = np.frombuffer(f.read(8), dtype="<u8")
        header = json.loads(f.read(int(n)))
    header.pop("__metadata__", None)
    return header, 8 + int(n)


def open_safetensors(path):
    """Memory-mapped 2-D tensor [vocab, dim] of the first matrix in the file, plus a converter to float32."""
    header, base = read_header(path)
    name = next(k for k, v in header.items() if len(v["shape"]) == 2)
    meta = header[name]
    begin = meta["data_offsets"][0]
    dt = DTYPES[meta["dtype"]]
    mm = np.memmap(path, dtype=dt, mode="r", offset=base + begin, shape=tuple(meta["shape"]))
    if meta["dtype"] == "BF16":
        return mm, lambda a: (a.astype(np.uint32) << 16).view(np.float32)
    return mm, lambda a: a.astype(np.float32)


def quantize_rows(rows):
    """Per-row symmetric 8-bit: scale = max|x| / 127 (float16), values rounded to int8."""
    scale = np.abs(rows).max(axis=1) / 127.0
    scale = np.maximum(scale, 1e-8).astype(np.float16)
    q = np.rint(rows / scale.astype(np.float32)[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale


class Table:
    """Token vectors by id, from a float safetensors file or the int8 file written by `int8`."""

    def __init__(self, table_dir, kind="auto"):
        d = Path(table_dir)
        int8 = d / INT8_NAME
        use_int8 = kind == "int8" or (kind == "auto" and not (d / "model.safetensors").exists() and int8.exists())
        if use_int8:
            z = np.load(int8)
            self.q, self.scale, self.kind = z["q"], z["scale"], "int8"
            self.rows, self.dim = self.q.shape
        else:
            self.mm, self.conv = open_safetensors(d / "model.safetensors")
            self.rows, self.dim = self.mm.shape
            self.kind = "float"

    def vectors(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        ids = np.clip(ids, 0, self.rows - 1)
        if self.kind == "int8":
            return self.q[ids].astype(np.float32) * self.scale[ids].astype(np.float32)[:, None]
        return self.conv(np.asarray(self.mm[ids]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class StaticEmbedder:
    def __init__(self, table_dir, mode="mean", components=1, idf=True, table="auto"):
        from tokenizers import Tokenizer

        if mode not in ("mean", "bestmatch"):
            raise ValueError(f"unknown mode {mode}")
        self.mode, self.components, self.idf = mode, components, idf
        self.table = Table(table_dir, table)
        tok = Tokenizer.from_file(str(Path(table_dir) / "tokenizer.json"))
        # tokenizers 1.0 separates the editable Tokenizer from the compiled one that encodes
        self.tok = tok.compile() if hasattr(tok, "compile") else tok
        self.name = f"static-{Path(table_dir).name}-{self.table.kind}-{mode}-c{components}{'' if idf else '-noidf'}"

    def encode_batch(self, texts):
        if hasattr(self.tok, "no_truncation"):  # older tokenizers: switch off padding and truncation in the file
            self.tok.no_truncation()
            self.tok.no_padding()
            return self.tok.encode_batch(texts, add_special_tokens=False)
        return self.tok.encode_batch(texts, add_special_tokens=False, padding=None, truncation=None)

    def token_ids(self, texts):
        enc = self.encode_batch(list(texts))
        return [np.asarray(e.ids[:MAX_TOKENS], dtype=np.int64) for e in enc]

    def idf_weights(self, section_ids):
        """Smoothed IDF over the sections: log((N + 1) / (df + 1)) + 1; unseen tokens get the maximum."""
        n = len(section_ids)
        df = {}
        for ids in section_ids:
            for t in set(ids.tolist()):
                df[t] = df.get(t, 0) + 1

        def weights(ids):
            if not self.idf:
                return np.ones(len(ids), dtype=np.float32)
            return np.array([math.log((n + 1) / (df.get(t, 0) + 1)) + 1 for t in ids.tolist()], dtype=np.float32)

        return weights

    def weighted_mean(self, ids_list, weights):
        out = np.zeros((len(ids_list), self.table.dim), dtype=np.float32)
        for i, ids in enumerate(ids_list):
            if len(ids):
                w = weights(ids)
                out[i] = (self.table.vectors(ids) * w[:, None]).sum(axis=0) / w.sum()
        return out

    def common_direction(self, sec_vecs):
        """Session mean and the first principal components of the centered section vectors."""
        mu = sec_vecs.mean(axis=0)
        k = min(self.components, len(sec_vecs) - 1)
        if k <= 0:
            return mu, np.zeros((0, sec_vecs.shape[1]), dtype=np.float32)
        _, _, vt = np.linalg.svd(sec_vecs - mu, full_matrices=False)
        return mu, vt[:k]

    def similarities(self, sections, queries):
        s_ids, q_ids = self.token_ids(sections), self.token_ids(queries)
        weights = self.idf_weights(s_ids)
        s_vec = self.weighted_mean(s_ids, weights)
        q_vec = self.weighted_mean(q_ids, weights)
        mu, pcs = self.common_direction(s_vec)
        if self.mode == "bestmatch":
            return self.best_match(s_ids, q_ids, weights, mu)
        s_vec, q_vec = s_vec - mu, q_vec - mu
        for pc in pcs:
            s_vec = s_vec - np.outer(s_vec @ pc, pc)
            q_vec = q_vec - np.outer(q_vec @ pc, pc)
        return unit(q_vec) @ unit(s_vec).T

    def best_match(self, s_ids, q_ids, weights, mu):
        """Mean over request tokens of the best cosine against the section tokens, IDF-weighted."""
        sec = [unit(self.table.vectors(np.unique(ids)) - mu) if len(ids) else None for ids in s_ids]
        sims = np.zeros((len(q_ids), len(s_ids)), dtype=np.float32)
        for qi, ids in enumerate(q_ids):
            if not len(ids):
                continue
            uniq, first = np.unique(ids, return_index=True)
            w = weights(ids)[first]
            qv = unit(self.table.vectors(uniq) - mu)
            for si, sv in enumerate(sec):
                if sv is not None:
                    sims[qi, si] = float(((qv @ sv.T).max(axis=1) * w).sum() / w.sum())
        return sims


def fetch(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": "tona-measurement"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if dest is None:
            return r.read()
        tmp = Path(str(dest) + ".part")
        with open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
        return None


def card_license(repo):
    api = json.loads(fetch(f"https://huggingface.co/api/models/{repo}"))
    meta_license = (api.get("cardData") or {}).get("license")
    readme = fetch(f"https://huggingface.co/{repo}/resolve/main/README.md").decode("utf-8", "replace")
    front = readme.split("---")[1] if readme.startswith("---") else ""
    m = re.search(r"^license:\s*(\S+)", front, re.M)
    langs = (api.get("cardData") or {}).get("language") or []
    return meta_license, (m.group(1) if m else None), langs


def cmd_prepare(args):
    meta, front, langs = card_license(args.repo)
    print(f"repo {args.repo}\n  license (API cardData): {meta}\n  license (README front matter): {front}")
    print(f"  languages on the card: {len(langs)}: {' '.join(langs)}")
    if meta not in OPEN_LICENSES or front != meta:
        sys.exit(f"license {meta}/{front} is not one of {OPEN_LICENSES}; not downloading")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        for prefix in ("", SUBDIR + "/"):
            url = f"https://huggingface.co/{args.repo}/resolve/main/{prefix}{name}"
            try:
                fetch(url, out / name)
                break
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
        else:
            sys.exit(f"{name} not found in {args.repo}")
        print(f"  downloaded {name}: {(out / name).stat().st_size} bytes")


def cmd_int8(args):
    table = Table(args.table_dir, "float")
    q = np.empty((table.rows, table.dim), dtype=np.int8)
    scale = np.empty(table.rows, dtype=np.float16)
    for lo in range(0, table.rows, 20_000):
        hi = min(lo + 20_000, table.rows)
        q[lo:hi], scale[lo:hi] = quantize_rows(table.vectors(np.arange(lo, hi)))
    np.savez(args.out, q=q, scale=scale)
    print(f"{args.out}: {table.rows} x {table.dim}, {Path(args.out).stat().st_size} bytes")


def cmd_size(args):
    d = Path(args.table_dir)
    header, _ = read_header(d / "model.safetensors")
    rows, dim = next(v["shape"] for v in header.values() if len(v["shape"]) == 2)
    tok = (d / "tokenizer.json").stat().st_size
    print(f"table {rows} x {dim}; tokenizer.json {tok} bytes (full; a cut vocabulary needs a matching tokenizer)")
    print("Cut = the first N token ids of the tokenizer vocabulary. The id order is only a proxy for frequency.")
    print("rows      int8 table (rows*dim + 2 bytes scale per row)")
    for n in (rows, *[c for c in CUTS if c < rows]):
        print(f"{n:<9} {n * (dim + 2) / 1e6:8.1f} MB  (float32 {n * dim * 4 / 1e6:8.1f} MB)")


def cmd_demo(args):
    pairs = [
        "The database migration failed because the column already exists.",
        "Wir haben die Konfiguration der Anmeldung im Server geaendert.",
        "Unit tests for the parser pass after fixing the regular expression.",
    ]
    queries = ["Why did the schema update break?", "Was wurde an der Authentifizierung umgestellt?"]
    for kind in ("float", "int8"):
        if kind == "int8" and not (Path(args.table_dir) / INT8_NAME).exists():
            continue
        for mode in ("mean", "bestmatch"):
            emb = StaticEmbedder(args.table_dir, mode=mode, table=kind)
            print(emb.name)
            print(np.round(emb.similarities(pairs, queries), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("int8")
    p.add_argument("--table-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_int8)
    p = sub.add_parser("size")
    p.add_argument("--table-dir", required=True)
    p.set_defaults(fn=cmd_size)
    p = sub.add_parser("demo")
    p.add_argument("--table-dir", required=True)
    p.set_defaults(fn=cmd_demo)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
