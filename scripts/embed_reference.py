#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Asks a running llama-server (llama.cpp, started with --embedding --pooling last) for the token ids and the embedding
of every text of a JSONL file, one request per text: the independent reference for tona-embed.
Usage: scripts/embed_reference.py --url http://127.0.0.1:PORT --in TEXTS.jsonl --out VECTORS.jsonl --ids-out IDS.jsonl
       scripts/embed_reference.py --url URL --in TEXTS.jsonl --batch N --repeat R
       (throughput: R timed passes with N texts per request)
"""

import argparse
import json
import sys
import time
import urllib.request


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def reference(a: argparse.Namespace, texts: list[str]) -> None:
    with open(a.out, "w", encoding="utf-8") as fv, open(a.ids_out, "w", encoding="utf-8") as fi:
        for i, t in enumerate(texts):
            ids = post(a.url + "/tokenize", {"content": t, "add_special": True, "parse_special": False})["tokens"]
            emb = post(a.url + "/v1/embeddings", {"input": t})["data"][0]["embedding"]
            fi.write(json.dumps({"i": i, "ids": ids}) + "\n")
            fv.write(json.dumps({"i": i, "embedding": emb}) + "\n")


def throughput(a: argparse.Namespace, texts: list[str]) -> None:
    n_tokens = sum(len(post(a.url + "/tokenize", {"content": t, "add_special": True})["tokens"]) for t in texts)
    for rep in range(a.repeat):
        t0 = time.perf_counter()
        for i in range(0, len(texts), a.batch):
            post(a.url + "/v1/embeddings", {"input": texts[i : i + a.batch]})
        dt = time.perf_counter() - t0
        print(
            json.dumps({"pass": rep, "tokens": n_tokens, "seconds": dt, "tokens_per_s": n_tokens / dt}), file=sys.stderr
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out")
    ap.add_argument("--ids-out")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    with open(a.inp, encoding="utf-8") as f:
        texts = [json.loads(line) for line in f if line.strip()]
    if a.batch:
        throughput(a, texts)
    else:
        reference(a, texts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
