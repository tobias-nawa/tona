#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Arm D of the recall comparison: meaning search with the token embedding table of the loaded model itself.

The table (token_embd.weight of the GGUF) is in memory anyway while the model runs, so this needs no download and
no extra RAM. A text becomes the IDF-weighted mean of the vectors of its tokens (IDF over the sections of the
session, token level). The common direction is removed: the mean vector over the sections is subtracted, then the
first 1 to 2 principal components of the section vectors are projected out (Mu and Viswanath 2018, Arora et al.
2017). Similarity is the cosine. Mode "max" instead takes, for each request token, the best cosine over the section
tokens and averages these with the IDF weights of the request tokens.

Measurement code only: numpy and the gguf reader (third-party, in work/src/llama.cpp/gguf-py) are imported here and
are not part of the product. Tokenizing uses the real tokenizer through tona-tokenize (it parses the header and maps
the file lazily; only the vocabulary is touched). Only the table rows of the token ids that occur are converted.

Models: Inkling-2-Mini-GSQ-RCO-IQ3_S (BF16 table), Ornith-1.5-35B-Q4_K_M (Q4_K table, the one other model) and, as
a control with an embedding model's table, Qwen3-Embedding-0.6B-Q8_0 (Q8_0 table).

Run commands (machine free):

    PY=work/venv-test/bin/python
    export PYTHONPATH=work/src/llama.cpp/gguf-py
    TV=tools/compaction/recall_tokvec.py
    $PY $TV --stats work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
    $PY $TV --selftest work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --bin work/build/cpu/tona-tokenize
    $PY $TV --selftest work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf --mode max --components 2
    $PY $TV --selftest work/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf

The bench harness imports TokenTableEmbedder(gguf_path, tokenize_bin, mode, components, cache_dir) and calls
similarities(sections, queries). Scratch and caches: work/tmp/recall-tokvec/.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf import GGUFReader
from gguf.quants import dequantize

REPO = Path(__file__).resolve().parents[2]
SELFTEST = REPO / "bench" / "quality" / "recall-tokvec-selftest.json"
SCRATCH = REPO / "work" / "tmp" / "recall-tokvec"
TABLE = "token_embd.weight"


def find_table(reader):
    for t in reader.tensors:
        if t.name == TABLE:
            return t
    raise SystemExit(f"{TABLE} not found")


def table_stats(gguf_path):
    """Print dtype, shape, file offset and size of the token table; the engine holds it in memory already."""
    t = find_table(GGUFReader(gguf_path))
    mb = t.n_bytes / 1e6
    print(
        f"{Path(gguf_path).name}: {TABLE} dtype={t.tensor_type.name} shape(dim,tokens)={list(map(int, t.shape))} "
        f"offset={int(t.data_offset)} size={mb:.1f} MB (extra RAM: none, loaded with the model)"
    )


def rows_to_float(tensor, ids):
    """Table rows of the given ids as float32 [len(ids), dim]."""
    raw = tensor.data[ids]
    kind = tensor.tensor_type.name
    if kind == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if kind in ("F16", "F32"):
        return raw.astype(np.float32)
    return dequantize(raw, tensor.tensor_type).astype(np.float32)


def byte_decoder():
    """Inverse of the byte-level BPE character map (GPT-2 style)."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = list(keep), 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(keep, chars, strict=True)}


def token_text(raw, decoder):
    s = raw.replace("\u2581", " ")
    try:
        return bytes(decoder[c] for c in s).decode("utf-8", errors="ignore")
    except KeyError:
        return s


def keep_mask(reader, ids):
    """True for ids whose token text holds a letter (drops whitespace, punctuation, digits only, specials)."""
    field = reader.fields["tokenizer.ggml.tokens"]
    dec = byte_decoder()
    out = []
    for i in ids:
        if i >= len(field.data):
            out.append(False)
            continue
        raw = bytes(field.parts[field.data[i]]).decode("utf-8", errors="ignore")
        if raw.startswith("<") and raw.endswith(">") and len(raw) > 2:
            out.append(False)
            continue
        out.append(any(c.isalpha() for c in token_text(raw, dec)))
    return out


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class TokenTableEmbedder:
    def __init__(self, gguf_path, tokenize_bin, mode="mean", components=1, cache_dir=None):
        if mode not in ("mean", "max"):
            raise ValueError("mode must be mean or max")
        self.path = Path(gguf_path)
        self.bin = str(tokenize_bin)
        self.mode = mode
        self.components = components
        self.cache = Path(cache_dir) if cache_dir else SCRATCH
        self.cache.mkdir(parents=True, exist_ok=True)
        self.name = f"tokvec-{self.path.stem}"
        self._reader = None
        self._tok = None

    def reader(self):
        if self._reader is None:
            self._reader = GGUFReader(str(self.path))
        return self._reader

    def tokenize(self, texts):
        """Token ids per text, cached by text hash."""
        cache_file = self.cache / f"{self.path.stem}.tokens.json"
        known = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        todo = sorted({t for t in texts if sha(t) not in known})
        if todo:
            with tempfile.TemporaryDirectory(dir=self.cache) as d:
                cases = Path(d) / "cases.json"
                cases.write_text(json.dumps(todo))
                cmd = [self.bin, str(self.path), "--json", str(cases), "--no-special"]
                res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            for t, ids in zip(todo, json.loads(res.stdout), strict=True):
                known[sha(t)] = ids
            cache_file.write_text(json.dumps(known))
        return [known[sha(t)] for t in texts]

    def vectors(self, ids):
        """Dict id -> float32 vector for the kept ids; cached by file name and id set."""
        ids = sorted(set(ids))
        key = sha(",".join(map(str, ids)))
        cache_file = self.cache / f"{self.path.stem}.rows.{key}.npz"
        if cache_file.exists():
            z = np.load(cache_file)
            return dict(zip(z["ids"].tolist(), z["rows"], strict=True))
        reader = self.reader()
        kept = [i for i, k in zip(ids, keep_mask(reader, ids), strict=True) if k]
        rows = rows_to_float(find_table(reader), kept)
        np.savez(cache_file, ids=np.array(kept, dtype=np.int64), rows=rows)
        return dict(zip(kept, rows, strict=True))

    def similarities(self, sections, queries):
        """Cosine matrix [len(queries), len(sections)]."""
        toks = self.tokenize(list(sections) + list(queries))
        table = self.vectors([i for ids in toks for i in ids])
        sec = [[i for i in ids if i in table] for ids in toks[: len(sections)]]
        qry = [[i for i in ids if i in table] for ids in toks[len(sections) :]]
        df = Counter(i for ids in sec for i in set(ids))
        n = len(sec)
        idf = {i: math.log((n + 1) / (df.get(i, 0) + 1)) + 1.0 for i in table}
        basis = self.common_basis(sec, table, idf)
        if self.mode == "max":
            return self.sim_max(sec, qry, table, idf, basis)
        return self.sim_mean(sec, qry, table, idf, basis)

    def weighted_mean(self, ids, table, idf):
        dim = len(next(iter(table.values())))
        if not ids:
            return np.zeros(dim, dtype=np.float32)
        w = np.array([idf[i] for i in ids], dtype=np.float32)
        return (w[:, None] * np.stack([table[i] for i in ids])).sum(0) / w.sum()

    def common_basis(self, sec, table, idf):
        """Mean of the section vectors and the top principal directions to remove."""
        m = np.stack([self.weighted_mean(ids, table, idf) for ids in sec])
        mu = m.mean(0)
        k = min(self.components, max(len(sec) - 1, 0))
        if k == 0:
            return mu, np.zeros((0, m.shape[1]), dtype=np.float32)
        _, _, vt = np.linalg.svd(m - mu, full_matrices=False)
        return mu, vt[:k].astype(np.float32)

    @staticmethod
    def clean(v, basis):
        mu, pcs = basis
        v = v - mu
        return v - (v @ pcs.T) @ pcs if len(pcs) else v

    @staticmethod
    def unit(m):
        norm = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.maximum(norm, 1e-9)

    def sim_mean(self, sec, qry, table, idf, basis):
        s = np.stack([self.clean(self.weighted_mean(ids, table, idf), basis) for ids in sec])
        q = np.stack([self.clean(self.weighted_mean(ids, table, idf), basis) for ids in qry])
        return self.unit(q) @ self.unit(s).T

    def sim_max(self, sec, qry, table, idf, basis):
        sec_u = [self.unit(np.stack([self.clean(table[i], basis) for i in set(ids)])) if ids else None for ids in sec]
        out = np.zeros((len(qry), len(sec)), dtype=np.float32)
        for qi, ids in enumerate(qry):
            uniq = sorted(set(ids))
            if not uniq:
                continue
            qv = self.unit(np.stack([self.clean(table[i], basis) for i in uniq]))
            w = np.array([idf[i] for i in uniq], dtype=np.float32)
            for si, su in enumerate(sec_u):
                if su is not None:
                    out[qi, si] = float((w * (qv @ su.T).max(1)).sum() / w.sum())
        return out


def selftest(args):
    data = json.loads(SELFTEST.read_text())["sentences"]
    texts = [d["text"] for d in data]
    emb = TokenTableEmbedder(args.selftest, args.bin, args.mode, args.components, args.cache)
    sims = emb.similarities(texts, texts)
    labels = [f"{d['meaning'][:5]}-{d['lang']}" for d in data]
    print(f"{emb.name} mode={args.mode} components={args.components}")
    print(" " * 11 + " ".join(f"{label:>9}" for label in labels))
    for label, row in zip(labels, sims, strict=True):
        print(f"{label:>10} " + " ".join(f"{v:9.2f}" for v in row))
    same = [sims[i, j] for i in range(len(data)) for j in range(i) if data[i]["meaning"] == data[j]["meaning"]]
    diff = [sims[i, j] for i in range(len(data)) for j in range(i) if data[i]["meaning"] != data[j]["meaning"]]
    print(f"mean cosine same meaning {np.mean(same):.2f}, different meaning {np.mean(diff):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stats", metavar="GGUF", help="print dtype, shape, offset and size of the token table")
    ap.add_argument("--selftest", metavar="GGUF", help="cosine matrix of ten sentences in three languages")
    ap.add_argument("--bin", default=str(REPO / "work" / "build" / "cpu" / "tona-tokenize"))
    ap.add_argument("--mode", choices=["mean", "max"], default="mean")
    ap.add_argument("--components", type=int, default=1)
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()
    if args.stats:
        table_stats(args.stats)
    if args.selftest:
        selftest(args)
    if not (args.stats or args.selftest):
        ap.print_help()


if __name__ == "__main__":
    main()
