#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Checks /v1/embeddings of a running engine server: batch input, base64 form, refused inputs, vectors to a file.
Usage: scripts/embed_api_check.py --url http://127.0.0.1:PORT --in TEXTS.jsonl --out VECTORS.jsonl
Compare the output with the vectors of tona-embed: scripts/embed_compare.py.
"""

import argparse
import base64
import json
import struct
import urllib.error
import urllib.request


def post(url: str, body: dict) -> dict:
    head = {"Content-Type": "application/json"}
    req = urllib.request.Request(url + "/v1/embeddings", json.dumps(body).encode(), head)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.inp, encoding="utf-8") as f:
        texts = [json.loads(line) for line in f if line.strip()]
    full = post(a.url, {"model": "x", "input": texts})
    assert full["object"] == "list"
    assert [d["index"] for d in full["data"]] == list(range(len(texts)))
    b64 = post(a.url, {"model": "x", "input": texts[:3], "encoding_format": "base64"})
    raw = base64.b64decode(b64["data"][0]["embedding"])
    vec = struct.unpack(f"<{len(raw) // 4}f", raw)
    assert max(abs(x - y) for x, y in zip(vec, full["data"][0]["embedding"], strict=True)) < 1e-6
    single = post(a.url, {"input": texts[0]})
    print("usage", full["usage"], "single", len(single["data"]), "dim", len(full["data"][0]["embedding"]))
    for body in ({"input": []}, {"input": [1, 2]}, {}):
        try:
            post(a.url, body)
            print("NOT REFUSED", body)
            return 1
        except urllib.error.HTTPError as e:
            print("refused", e.code)
    with open(a.out, "w", encoding="utf-8") as f:
        for d in full["data"]:
            f.write(json.dumps({"i": d["index"], "embedding": d["embedding"]}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
