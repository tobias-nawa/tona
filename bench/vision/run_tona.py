#!/usr/bin/env python3
"""Run the vision yardstick against tona-server (OpenAI API): one request per image and question, greedy.

Writes one JSON line per request: answer, correctness, prompt tokens with and without the image, wall time.
Usage: run_tona.py --url http://127.0.0.1:PORT --out FILE [--rounds N] [--only id,id]
"""

import argparse
import base64
import json
import pathlib
import re
import time
import urllib.request

HERE = pathlib.Path(__file__).parent


def post(url, body):
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def body_for(question, image_path):
    content = [{"type": "text", "text": question}]
    if image_path:
        b64 = base64.b64encode(image_path.read_bytes()).decode()
        content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
    return {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 48}


def correct(answer, accept):
    a = re.sub(r"\s+", " ", answer.lower())
    return any(x.lower() in a for x in accept)


def one(url, item):
    base = post(url, body_for(item["q"], None))["usage"]["prompt_tokens"]
    t0 = time.perf_counter()
    r = post(url, body_for(item["q"], HERE / "images" / (item["id"] + ".png")))
    wall = time.perf_counter() - t0
    ans = (r["choices"][0]["message"]["content"] or "").strip()
    return {
        "id": item["id"], "kind": item["kind"], "answer": ans, "ok": correct(ans, item["accept"]),
        "prompt_tokens": r["usage"]["prompt_tokens"], "image_tokens": r["usage"]["prompt_tokens"] - base,
        "wall_s": round(wall, 3),
    }  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    items = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line]
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]
    with open(a.out, "w", encoding="utf-8") as out:
        for rnd in range(a.rounds):
            for it in items:
                rec = one(a.url, it)
                rec["round"] = rnd
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
