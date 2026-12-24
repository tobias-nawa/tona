#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The words call of the product (a short second call after the section summary) with several wordings of its
instruction, for the recall bench (#1637). Sends to a running tona-server; per section one summary call (cached,
shared by all wordings) and one words call with the strict two-list schema of the engine.

Wordings: ref (the instruction of the engine), tr (the user's list holds the key terms of the section in the user's
language: the compound, its parts, usual variants).

    recall_words_call.py --server URL --set 4 --variant tr --out DIR [--sessions 6] [--sample-lang-from facts]
Output: DIR/words.<set>.<variant>.json ({session: {section index: [word, ...]}}) for recall_bench.py --words, and
DIR/calls.<set>.<variant>.jsonl (tokens and seconds per call).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_facts as rf
import recall_words_gen as wg

MAX_WORD_BYTES = 48
SCHEMA = {
    "type": "object",
    "properties": {
        "words_en": {"type": "array", "items": {"type": "string"}},
        "words_user": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["words_en", "words_user"],
    "additionalProperties": False,
}
ASK_REF = (
    "Now write the terms a person would type to find this section again without knowing its names: other names "
    "for the same things, the general term, a plain description of what an identifier or setting does. Never "
    'repeat a word of the section. Answer with one JSON object: "words_en" holds up to {n} lower-case words or '
    'short phrases in English, "words_user" holds up to {n} in the language of the user\'s messages (below). No '
    "word may stand in both lists: if the user writes English, the second list holds other English terms, the way "
    "that user would put it."
)
ASK_TR = (
    'Now write the words a person would type to find this section again. "words_user" holds the key terms of the '
    "section (a thing, a setting, a place, a rule; not names, numbers or code, those are found as they are) in the "
    "language of the user's messages (below): each term as the usual compound word, then its separate parts, then "
    'one or two usual variants. "words_en" holds other English names and the general term for the same things. '
    "Never repeat a word of the section. Up to {n} lower-case words or short phrases per list. Answer with one "
    'JSON object with the keys "words_en" and "words_user".'
)
ASKS = {"ref": ASK_REF, "tr": ASK_TR}
SUMMARY_ASK = (
    "Summarize this section of a work session in one or two sentences: what was decided, set or done, with the "
    'exact values. Answer with one JSON object with the key "section_summary".'
)


def post(url, messages, schema, max_tokens):
    body = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    for attempt in range(4):  # a pass that fails on a busy machine is asked again
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                res = json.loads(r.read())
            break
        except urllib.error.HTTPError:
            if attempt == 3:
                raise
            time.sleep(5)
    use = res.get("usage", {})
    return {
        "content": res["choices"][0]["message"].get("content") or "",
        "finish": res["choices"][0].get("finish_reason"),
        "prompt_tokens": use.get("prompt_tokens", 0),
        "tokens": use.get("completion_tokens", 0),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def user_sample(set_name, seed, lines=3):
    """The user's messages in the second language of the set, as the session holds them: the statements of the facts
    that the session states in that language. The facts that the session states in English are never in it, because the
    German or French questions about them are the test (a sample with their translations would give the answer away)."""
    rf.select(set_name)
    _msgs, facts = rb.build_session(seed)
    out = []
    for p in facts:
        if p["lang"] == "de":
            out.append("- " + rf.GERMAN["user"].format(**rf.fact(p["fact"])))
        if len(out) == lines:
            break
    return "\n".join(out)


def parse_list(doc, key, limit):
    out = []
    for w in doc.get(key, []) if isinstance(doc.get(key), list) else []:
        w = " ".join(str(w).lower().split())
        if w and len(w.encode()) <= MAX_WORD_BYTES and "\n" not in w and w not in out:
            out.append(w)
    return out[:limit]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--set", required=True, choices=("3", "4", "5"))
    ap.add_argument("--variant", required=True, choices=sorted(ASKS))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--per-list", type=int, default=8, help="most words kept per list")
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.set}.{a.variant}"
    summaries_file = a.out / f"summaries.{a.set}.json"
    summaries = json.loads(summaries_file.read_text()) if summaries_file.exists() else {}
    words, calls = {}, a.out / f"calls.{tag}.jsonl"
    done = {}  # a stopped run goes on where it was
    if calls.exists():
        for line in calls.read_text().splitlines():
            rec = json.loads(line)
            done[rec["id"]] = rec
    else:
        calls.write_text("")
    for seed in range(a.sessions):
        rf.select(a.set)
        msgs, _facts = rb.build_session(seed)
        sample = user_sample(a.set, seed)
        words[str(seed)] = {}
        for idx, sec in enumerate(wg.sections_of(a.probe, msgs, a.out)):
            text = wg.section_text(msgs, sec["first"], sec["last"])
            req = [{"role": "user", "content": f"<section>\n{text}\n</section>\n\n{SUMMARY_ASK}"}]
            key = f"{seed}/{idx}"
            if key not in summaries:
                summaries[key] = post(
                    a.server,
                    req,
                    {
                        "type": "object",
                        "properties": {"section_summary": {"type": "string"}},
                        "required": ["section_summary"],
                        "additionalProperties": False,
                    },
                    160,
                )["content"]
                summaries_file.write_text(json.dumps(summaries))
            ask = ASKS[a.variant].format(n=a.per_list)
            ask += "\n\nHow the user writes in this session:\n" + sample
            new = key not in done
            history = [*req, {"role": "assistant", "content": summaries[key]}, {"role": "user", "content": ask}]
            rec = post(a.server, history, SCHEMA, a.max_tokens) if new else done[key]
            try:
                doc = json.loads(rec["content"])
            except ValueError:
                doc = {}
            ws = parse_list(doc, "words_user", a.per_list) + [w for w in parse_list(doc, "words_en", a.per_list)]
            words[str(seed)][str(idx)] = ws
            if new:
                with calls.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps({"id": key, **rec, "n_words": len(ws), "parsed": bool(doc)}, ensure_ascii=False)
                        + "\n"
                    )
        print(f"{tag} {seed}: {len(words[str(seed)])} sections", flush=True)
        (a.out / f"words.{tag}.json").write_text(json.dumps(words, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
