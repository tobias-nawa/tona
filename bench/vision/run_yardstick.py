#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Run the vision yardstick against an OpenAI-compatible server (llama-server --mmproj).

Per image and round: answer, correctness, prompt tokens with and without the image, prefill and decode
timings from the server, and the encoder time parsed from the server log (llama.cpp prints it per image).
"""

import argparse
import base64
import json
import pathlib
import re
import time
import urllib.request

HERE = pathlib.Path(__file__).parent
TS = r"^(\d+)\.(\d+)\.(\d+)\.(\d+) "
ENC_START = re.compile(TS + r".*encoding mtmd batch", re.M)
ENC_END = re.compile(TS + r".*decoding image batch", re.M)
IMG_DEC = re.compile(r"image decoded \(batch [^)]*\) in (\d+) ms")


def stamp_ms(m):
    mi, s, ms, us = (int(x) for x in m.groups())
    return (mi * 60 + s) * 1000 + ms + us / 1000


def post(url, body):
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def body_for(question, image_path):
    content = [{"type": "text", "text": question}]
    if image_path:
        b64 = base64.b64encode(image_path.read_bytes()).decode()
        content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
    return {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 48,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def log_tail(path, pos):
    with open(path, "rb") as f:
        f.seek(pos)
        data = f.read().decode("utf-8", "replace")
    return data, pos + len(data.encode())


def correct(answer, accept):
    a = re.sub(r"\s+", " ", answer.lower())
    return any(x.lower() in a for x in accept)


def one(url, log, item):
    img = HERE / "images" / (item["id"] + ".png")
    base = post(url, body_for(item["q"], None))["usage"]["prompt_tokens"]
    pos = pathlib.Path(log).stat().st_size
    t0 = time.perf_counter()
    r = post(url, body_for(item["q"], img))
    wall = time.perf_counter() - t0
    chunk, _ = log_tail(log, pos)
    starts = [stamp_ms(m) for m in ENC_START.finditer(chunk)]
    ends = [stamp_ms(m) for m in ENC_END.finditer(chunk)]
    enc = round(sum(e - b for b, e in zip(starts, ends, strict=False)), 1) if starts and ends else None
    dec = [int(x) for x in IMG_DEC.findall(chunk)]
    tm = r.get("timings", {})
    ans = r["choices"][0]["message"]["content"] or ""
    return {
        "id": item["id"], "kind": item["kind"], "answer": ans.strip(), "ok": correct(ans, item["accept"]),
        "prompt_tokens": r["usage"]["prompt_tokens"], "image_tokens": r["usage"]["prompt_tokens"] - base,
        "encode_ms": enc, "image_decode_ms": sum(dec) if dec else None,
        "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
        "predicted_per_second": tm.get("predicted_per_second"), "wall_s": round(wall, 3),
    }  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    items = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line]
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]
    with open(a.out, "w", encoding="utf-8") as out:
        for rnd in range(a.rounds):
            for it in items:
                rec = one(a.url, a.log, it)
                rec["round"] = rnd
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
