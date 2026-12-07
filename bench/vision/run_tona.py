#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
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


def img_part(image_id):
    b64 = base64.b64encode((HERE / "images" / (image_id + ".png")).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}


def body_for(item, with_images, llama=False):
    """Messages of one item: earlier turns (history) first, the images in the first user turn, the question last."""
    ids = (item.get("images") or [item["id"]]) if with_images else []
    turns = [*item.get("history", []), {"q": item["q"]}]
    msgs = []
    for k, t in enumerate(turns):
        content = [{"type": "text", "text": t["q"]}]
        if k == 0:
            content = [img_part(i) for i in ids] + content
        msgs.append({"role": "user", "content": content})
        if "a" in t:
            msgs.append({"role": "assistant", "content": t["a"]})
    body = {"messages": msgs, "temperature": 0, "max_tokens": 48}
    if llama:
        body.update({"cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    return body


def correct(answer, accept):
    a = re.sub(r"\s+", " ", answer.lower())
    return any(x.lower() in a for x in accept)


def one(url, item, llama):
    base = post(url, body_for(item, False, llama))["usage"]["prompt_tokens"]
    t0 = time.perf_counter()
    r = post(url, body_for(item, True, llama))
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
    ap.add_argument("--questions", default="questions.jsonl", help="questions.jsonl or hard_questions.jsonl")
    ap.add_argument("--llama", action="store_true", help="llama-server: no prompt cache, thinking off")
    a = ap.parse_args()
    items = [json.loads(line) for line in (HERE / a.questions).read_text().splitlines() if line]
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]
    with open(a.out, "w", encoding="utf-8") as out:
        for rnd in range(a.rounds):
            for it in items:
                rec = one(a.url, it, a.llama)
                rec["round"] = rnd
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
