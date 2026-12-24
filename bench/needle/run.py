#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Greedy needle test in the chat format against a running server.

Every question is its own request against the same document: [document message, assistant acknowledgement, question].
Earlier questions and answers are not in the history, so a refusal or a cut answer cannot spoil the next question
(#1637). The server writes a checkpoint at the start of the last message, so the document prefix comes from the prompt
cache and a question costs a few dozen prompt tokens. Per text: the "single" needles one by one, then the "multi"
needles in one block answer. One JSONL line per needle with its outcome (outcome.py), plus one line per block with the
full answer and reasoning; a finished text is skipped on a second call, so a run can be resumed.

    run.py --url http://127.0.0.1:8096 --pool corp/code.txt --length 131072 --texts 0,1,2,3 --label off --out out/
"""

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haystack
import outcome

# A model that thinks first spends 100 to 1,000 tokens before the number (Inkling 2 Mini: about 500, one in 80 above
# 1,536) and up to 6,000 on a block of 20. 24 tokens cut every such answer (#1637).
MAX_SINGLE = 4096
MAX_BLOCK = 12000
ACK = "Understood. Ask your question about the file."


@dataclass
class Reply:
    content: str
    reasoning: str
    finish: str | None
    completion_tokens: int | None
    timings: dict


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # name the answer next to the code
        print(f"HTTP {e.code} on {path}: {e.read().decode(errors='replace')[:300]}", file=sys.stderr)
        raise


_MODEL: dict[str, str] = {}


def model_name(url: str) -> str:
    """Name of the model this server runs; a server that knows several models answers 404 for an unknown name."""
    if url not in _MODEL:
        with urllib.request.urlopen(url + "/v1/models", timeout=60) as r:
            data = json.load(r)["data"]
        pick = [m for m in data if m.get("active")] or [m for m in data if m.get("loaded")] or data
        _MODEL[url] = pick[0]["id"]
    return _MODEL[url]


def chat(url: str, messages: list[dict], max_tokens: int, thinking: str) -> Reply:
    body = {"model": model_name(url), "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if thinking != "auto":  # auto: leave the switch to the model's template
        body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    t0 = time.time()
    resp = post(url, "/v1/chat/completions", body)
    choice = resp["choices"][0]
    msg = choice["message"]
    timings = {**resp.get("timings", {}), "wall_s": time.time() - t0}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    done = (resp.get("usage") or {}).get("completion_tokens", timings.get("predicted_n"))
    return Reply(msg.get("content") or "", reasoning, choice.get("finish_reason"), done, timings)


def count_tokens(url: str, messages: list[dict]) -> int:
    body = {"model": model_name(url), "max_tokens": 1, "messages": messages}
    return post(url, "/v1/messages/count_tokens", body)["input_tokens"]


def document_message(doc: str) -> str:
    return f"Here is a long source file.\n\n```\n{doc}\n```"


def conversation(doc: str, question: str) -> list[dict]:
    """The document in a message of its own: the last message is the question, so the prefix is shared."""
    return [
        {"role": "user", "content": document_message(doc)},
        {"role": "assistant", "content": ACK},
        {"role": "user", "content": question},
    ]


def fit_document(url: str, units: list[str], seed: int, target: int, needles: list) -> str:
    """Document whose first request (with the longest question) is within 0.3 % of `target` tokens."""
    probe = "".join(units[:200])[:400_000]
    ratio = len(probe) / count_tokens(url, [{"role": "user", "content": probe}])  # characters per token
    chars = int(target * ratio)
    question = haystack.multi_question(needles, seed)
    for _ in range(6):
        doc = haystack.build_document(units, seed, chars, needles)
        n = count_tokens(url, conversation(doc, question))
        if abs(n - target) <= target * 0.003:
            return doc
        chars = int(chars * target / n)
    return doc


def record(meta: dict, n: haystack.Needle, result: str, extra: dict) -> dict:
    fields = {"needle": n.name, "mode": n.mode, "bin": n.bin, "frac": round(n.frac, 4), "code": n.code}
    return {**meta, **fields, "outcome": result, "hit": result == "correct", **extra}


def timing_fields(rep: Reply) -> dict:
    t = rep.timings
    keep = {k: t.get(k) for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_per_second", "wall_s")}
    return {**keep, "completion_tokens": rep.completion_tokens, "finish_reason": rep.finish}


def run_text(args: argparse.Namespace, units: list[str], idx: int, out) -> None:
    needles = haystack.make_needles(idx, args.hard)
    doc = fit_document(args.url, units, idx, args.length, needles)
    meta = {"label": args.label, "length": args.length, "text": idx, "hard": args.hard}
    singles = [n for n in needles if n.mode == "single"]
    random.Random(f"order-{idx}").shuffle(singles)
    first_prompt = None
    asked = 0
    for n in singles:
        rep = chat(args.url, conversation(doc, haystack.single_question(n)), args.max_single, args.thinking)
        first_prompt = first_prompt or (rep.timings["prompt_n"] + rep.timings["cache_n"])
        result = outcome.classify_single(rep.content, rep.finish, n.code)
        extra = {"answer": rep.content.strip()[:4000], "reasoning": rep.reasoning, **timing_fields(rep)}
        out.write(json.dumps(record(meta, n, result, extra)) + "\n")
        out.flush()
        check_reuse(args, rep.timings, first_prompt, asked)
        asked += 1
    multi = [n for n in needles if n.mode == "multi"]
    rep = chat(args.url, conversation(doc, haystack.multi_question(multi, idx)), args.max_block, args.thinking)
    check_reuse(args, rep.timings, first_prompt, asked)
    block = {**meta, "block": True, "answer": rep.content.strip(), "reasoning": rep.reasoning, **timing_fields(rep)}
    out.write(json.dumps(block) + "\n")
    for n, result in outcome.classify_block(rep.content, rep.finish, multi).items():
        by_name = next(m for m in multi if m.name == n)
        extra = {"finish_reason": rep.finish, "completion_tokens": rep.completion_tokens}
        out.write(json.dumps(record(meta, by_name, result, extra)) + "\n")
    out.write(json.dumps({**meta, "done": True, "prompt_tokens": first_prompt}) + "\n")
    out.flush()


def check_reuse(args: argparse.Namespace, t: dict, first_prompt: int, asked: int) -> None:
    """From the second request on the document must come from the cache; otherwise every question costs a prefill."""
    if asked < 1 or t["prompt_n"] <= 0.1 * first_prompt:
        return
    msg = f"request {asked + 1} computed {t['prompt_n']} of {first_prompt} tokens: no prefix reuse"
    if args.require_cache:
        raise SystemExit("ERROR: " + msg)
    print("WARNING: " + msg, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8096")
    ap.add_argument("--pool", required=True, help="text with '// ===== path =====' file headers (corpus.py)")
    ap.add_argument("--length", type=int, required=True, help="tokens of the first request")
    ap.add_argument("--texts", default="0,1,2", help="seeds of the texts, comma separated")
    ap.add_argument("--label", required=True, help="name of the variant (file name and column in the report)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hard", action="store_true", help="decoys: old revisions and a lookalike shelf per needle")
    ap.add_argument("--require-cache", action="store_true", help="abort when a later request recomputes the document")
    ap.add_argument("--max-single", type=int, default=MAX_SINGLE, help="token limit of a single answer")
    ap.add_argument("--max-block", type=int, default=MAX_BLOCK, help="token limit of the block answer (20 needles)")
    ap.add_argument(
        "--thinking",
        choices=["off", "on", "auto"],
        default="off",
        help="enable_thinking of the template; auto sends nothing (a model that thinks anyway needs the limits above)",
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    units = haystack.split_pool(Path(args.pool).read_text())
    for idx in [int(x) for x in args.texts.split(",")]:
        path = args.out / f"{args.label}{'-hard' if args.hard else ''}-{args.length}-t{idx}.jsonl"
        if path.exists() and '"done": true' in path.read_text():
            print(f"{path.name}: done, skipped", flush=True)
            continue
        t0 = time.time()
        with open(path, "w") as out:
            run_text(args, units, idx, out)
        print(f"{path.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
