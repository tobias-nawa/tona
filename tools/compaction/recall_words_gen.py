# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Search words written by the loaded model for every archived section of the recall bench sessions (arm A).

The model sees one section and the instruction, never a question of the bench. The words go to the probe as
search-only terms of the section (`extra_terms`), the way the engine would store them next to a section summary.
Calls are cached in a jsonl file, so a stopped run resumes.

Usage: recall_words_gen.py --probe PROBE --server URL --set 1|2|langs --out DIR [--sessions N]
Output: DIR/words.<set>.json ({session key: {section index: [word, ...]}}) and DIR/calls.<set>.jsonl (prompt tokens,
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


def ask(url, prompt, max_tokens, timeout=300):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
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


def session_set(name, n):
    if name == "langs":
        return {k: v[0] for k, v in rl.sessions(n).items()}
    rf.select(name)
    return {str(seed): rb.build_session(seed)[0] for seed in range(n)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--server", required=True)
    ap.add_argument("--set", required=True, choices=("1", "2", "langs"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--deadline", type=float, default=0.0, help="epoch seconds after which to stop (0: none)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    calls = a.out / f"calls.{a.set}.jsonl"
    cache = {}
    if calls.exists():
        for line in calls.read_text().splitlines():
            rec = json.loads(line)
            cache[rec["key"]] = rec
    words = {}
    for key, msgs in session_set(a.set, a.sessions).items():
        words[key] = {}
        for idx, sec in enumerate(sections_of(a.probe, msgs, a.out)):
            prompt = PROMPT.format(text=section_text(msgs, sec["first"], sec["last"]))
            ck = hashlib.sha256(prompt.encode()).hexdigest()[:20]
            if ck not in cache:
                if a.deadline and time.time() > a.deadline:
                    print("stage deadline reached; the output so far is kept", file=sys.stderr)
                    (a.out / f"words.{a.set}.json").write_text(json.dumps(words, ensure_ascii=False))
                    return 4
                rec = {"key": ck, **ask(a.server, prompt, a.max_tokens)}
                cache[ck] = rec
                with calls.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            words[key][str(idx)] = parse_words(cache[ck]["content"])
        print(f"{a.set} {key}: {len(words[key])} sections", flush=True)
    (a.out / f"words.{a.set}.json").write_text(json.dumps(words, ensure_ascii=False))
    recs = [cache[k] for k in cache]
    print(f"calls {len(recs)}; completion tokens per section {sum(r['tokens'] for r in recs) / max(len(recs), 1):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
