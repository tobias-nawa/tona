# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Search words written by the loaded model for every archived section of the recall bench sessions (arm A).

The model sees one section and the instruction, never a question of the bench. The words go to the probe as
search-only terms of the section (`extra_terms`), the way the engine would store them next to a section summary.
Calls are cached in a jsonl file, so a stopped run resumes.

Variant A1b (--prompt b|c|d): one call per section returns a summary and words that do NOT stand in the section (other
names, the general term, the words of someone who does not know the project, the same in the other language of the
conversation). Reasoning is switched off through the request. The words are matched exactly only, and the engine
(add_search_terms) drops every word the section text holds already.

Usage: recall_words_gen.py --probe PROBE --server URL --set 1|2|3|langs --out DIR [--sessions N] [--prompt a|b|c|d]
Output: DIR/words.<set>.json ({session key: {section index: [word, ...]}}), for the variants also summary.<set>.json
and both.<set>.json (summary text and words as search-only terms), and DIR/calls.<set>.jsonl (prompt tokens,
completion tokens, seconds per call).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_facts as rf
import recall_langs as rl

PROMPT = (
    "Below is one section of a work session between a user and a coding assistant. Write 8 to 12 search words that a "
    "person could use later to find this section again: other words for the same things (synonyms), the same words "
    "in English and in the language of the chat, and the exact terms as they stand in code, such as setting names, "
    "file names and identifiers. Answer with one line of comma-separated lower-case words and nothing else.\n\n"
    "<section>\n{text}\n</section>"
)


_FORMAT = (
    "Answer with exactly two lines and nothing else:\nSUMMARY: one or two sentences on what was decided or done.\n"
    "WORDS: up to 12 comma-separated words or short phrases, lower case.\n\n"
)
_SAMPLE = "How the user writes elsewhere in the conversation:\n{sample}\n\n"
_SECTION = "<section>\n{text}\n</section>"
VARIANTS = {
    "b": (
        "Below is one section of a work session between a user and a coding assistant. Someone will later ask about "
        "what happened here and may not know the names used in it. In the WORDS line write only words that do NOT "
        "stand in the section: other names for the same things, the general term for each, the words somebody would "
        "use who does not know the project's names. Also write the same words in the language of the user's messages "
        "when it differs from the language of the section, and in English when the section is in another language. "
        "Never repeat a word of the section.\n"
    ),
    "c": (
        "Below is one section of a work session between a user and a coding assistant. Later the user will ask about "
        "something from this section, in different words than the ones used here. In the WORDS line write the words "
        "the user could use then: synonyms, broader and narrower terms, plain descriptions of what an identifier or "
        "setting does, and the same in every language that occurs in the conversation. Leave out every word that "
        "stands in the section.\n"
    ),
    "d": (
        "Below is one section of a work session between a user and a coding assistant. For every thing that was "
        "named, set or decided in this section, think of what else it could be called by a person who never saw the "
        "section (a synonym, a description, a general term, a translation) and write those in the WORDS line. A word "
        "that stands in the section is useless; do not write it.\n"
    ),
}


def variant_prompt(variant, text, sample):
    return VARIANTS[variant] + _FORMAT + _SAMPLE.format(sample=sample) + _SECTION.format(text=text)


def user_sample(msgs, n=2, width=160):
    """The first user messages of the conversation: what language the user writes in, not what was done."""
    users = [" ".join(m["content"].split())[:width] for m in msgs if m["role"] == "user" and m["content"].strip()]
    return "\n".join(f"- {u}" for u in users[:n]) or "-"


def section_text(msgs, first, last, limit=6000):
    parts = []
    for m in msgs[first:last]:
        calls = " ".join(f"{c['name']} {json.dumps(c['args'], ensure_ascii=False)}" for c in m.get("calls", []))
        parts.append(f"{m['role']}: {m['content']} {calls}".strip())
    text = "\n".join(parts)
    return text if len(text) <= limit else text[: limit // 2] + "\n[...]\n" + text[-limit // 2 :]


def sections_of(probe, msgs, scratch):
    """The archived sections as the engine cuts them, from the probe's section_list."""
    case = scratch / "sections.json"
    case.write_text(json.dumps({"messages": msgs, "queries": [{"id": "q", "text": "none none none"}]}))
    out = scratch / "sections.out.json"
    subprocess.run([str(probe), str(case), str(out)], check=True)
    return json.loads(out.read_text())["section_list"]


def ask(url, prompt, max_tokens, timeout=300, think=True):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    if not think:
        # the engine's own switches: the effort level (templates with an effort line) and the template flag
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    msg = res["choices"][0]["message"]
    use = res.get("usage", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": len(msg.get("reasoning_content") or ""),
        "finish": res["choices"][0].get("finish_reason"),
        "prompt_tokens": use.get("prompt_tokens", 0),
        "tokens": use.get("completion_tokens", 0),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def parse_words(text):
    words = []
    for part in text.replace("\n", ",").split(","):
        w = part.strip().strip(".;:\"'`*-").lower()
        if w and w not in words:
            words.append(w)
    return words[:12]


def parse_two_lines(text):
    """(summary, words) of the SUMMARY / WORDS answer; empty when a line is missing."""
    summary, words = "", []
    for line in text.splitlines():
        head, _, rest = line.partition(":")
        if head.strip().upper() == "SUMMARY":
            summary = rest.strip()
        elif head.strip().upper() == "WORDS":
            words = parse_words(rest)
    return summary, words


def session_set(name, n):
    if name == "langs":
        return {k: v[0] for k, v in rl.sessions(n).items()}
    rf.select(name)
    return {str(seed): rb.build_session(seed)[0] for seed in range(n)}


def gold_sections(name, seed, sections):
    """Indexes of the sections that hold a planted fact (tuning looks only at these)."""
    rf.select(name)
    _msgs, facts = rb.build_session(seed)
    at = [p["at"] for p in facts]
    return {i for i, s in enumerate(sections) if any(s["first"] <= a < s["last"] for a in at)}


def check_no_reasoning(rec, n):
    """The first answers must start at once: completion tokens close to the visible answer, no reasoning text."""
    est = len(rec["content"]) / 4 + 12
    print(
        f"self-check {n}: finish={rec['finish']} completion={rec['tokens']} answer~{est:.0f} "
        f"reasoning={rec['reasoning']}"
    )
    starts_at_once = rec["content"].lstrip().upper().startswith("SUMMARY")
    if rec["reasoning"] or not starts_at_once or rec["tokens"] > 2.5 * est + 30:
        print(
            "STOP: reasoning is not off (the answer does not start with SUMMARY, or the tokens are far above it)",
            file=sys.stderr,
        )
        return False
    return True


def write_outputs(out, tag, words, summaries, both):
    (out / f"words.{tag}.json").write_text(json.dumps(words, ensure_ascii=False))
    if any(summaries.values()):
        (out / f"summary.{tag}.json").write_text(json.dumps(summaries, ensure_ascii=False))
        (out / f"both.{tag}.json").write_text(json.dumps(both, ensure_ascii=False))


class Runner:
    """Calls the server once per distinct prompt (a jsonl cache makes a stopped run resumable) and keeps the answers."""

    def __init__(self, a, tag):
        self.a, self.tag = a, tag
        self.calls = a.out / f"calls.{tag}.jsonl"
        self.cache = {}
        self.new_calls = 0
        if self.calls.exists():
            for line in self.calls.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec

    def answer(self, prompt):
        """The cached record of a prompt; None when the stage deadline has passed, a string on a failed self-check."""
        a = self.a
        ck = hashlib.sha256(prompt.encode()).hexdigest()[:20]
        if ck in self.cache:
            return self.cache[ck]
        if a.deadline and time.time() > a.deadline:
            return None
        reasoning_on = a.prompt == "a"
        rec = {"key": ck, **ask(a.server, prompt, a.max_tokens, think=reasoning_on)}
        self.cache[ck] = rec
        self.new_calls += 1
        if not reasoning_on and self.new_calls <= 3 and not check_no_reasoning(rec, self.new_calls):
            return "stop"
        with self.calls.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def store(a, key, idx, rec, bags):
    words, summaries, both = bags
    if a.prompt == "a":
        words[key][str(idx)] = parse_words(rec["content"])
        return
    summary, ws = parse_two_lines(rec["content"])
    words[key][str(idx)] = ws
    summaries[key][str(idx)] = [summary] if summary else []
    both[key][str(idx)] = ([summary] if summary else []) + ws


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--server", required=True)
    ap.add_argument("--set", required=True, choices=("1", "2", "3", "4", "5", "langs"))
    ap.add_argument("--prompt", default="a", choices=("a", "b", "c", "d"), help="a: the first wording (A1)")
    ap.add_argument("--gold-only", type=int, default=0, help="tuning: only this many sections that hold a fact")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--deadline", type=float, default=0.0, help="epoch seconds after which to stop (0: none)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = a.set if a.prompt == "a" else f"{a.set}.{a.prompt}"
    run = Runner(a, tag)
    bags = ({}, {}, {})
    gold_left = a.gold_only
    for key, msgs in session_set(a.set, a.sessions).items():
        for bag in bags:
            bag[key] = {}
        secs = sections_of(a.probe, msgs, a.out)
        gold = gold_sections(a.set, int(key), secs) if a.gold_only and a.set != "langs" else None
        for idx, sec in enumerate(secs):
            if gold is not None and (idx not in gold or gold_left <= 0):
                continue
            gold_left -= 1 if gold is not None else 0
            text = section_text(msgs, sec["first"], sec["last"])
            question = (
                PROMPT.format(text=text) if a.prompt == "a" else variant_prompt(a.prompt, text, user_sample(msgs))
            )
            rec = run.answer(question)
            if rec == "stop":
                return 5
            if rec is None:
                print("stage deadline reached; the output so far is kept", file=sys.stderr)
                write_outputs(a.out, tag, *bags)
                return 4
            store(a, key, idx, rec, bags)
        print(f"{tag} {key}: {len(bags[0][key])} sections", flush=True)
    write_outputs(a.out, tag, *bags)
    recs = list(run.cache.values())
    print(f"calls {len(recs)}; completion tokens per section {sum(r['tokens'] for r in recs) / max(len(recs), 1):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
