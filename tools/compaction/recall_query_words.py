#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The question side of cross-language recall (#1637): the loaded model writes the key words of a question in English,
one short call per question, for recall_bench.py --query-words. In the product the call would run only when the plain
search finds nothing; the bench asks for every question and uses the words only where the plain search found nothing.

    recall_query_words.py --server URL --set 4 --out FILE [--sessions 6]
Output: FILE ({session: {query id: [word, ...]}}) and FILE.calls.jsonl (tokens and seconds per call).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_facts as rf
from recall_words_call import post

SCHEMA = {
    "type": "object",
    "properties": {"words": {"type": "array", "items": {"type": "string"}}},
    "required": ["words"],
    "additionalProperties": False,
}
ASK = (
    "Question: {q}\n\nWrite the key words of this question in English: the nouns and the other content words, each "
    "translated, a compound also as its parts, at most 8 words. Keep names, numbers and code as they are. Words that "
    'are already English stay. Answer as JSON {{"words": [...]}}.'
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--set", required=True, choices=("1", "2", "3", "4", "5"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=6)
    a = ap.parse_args(argv)
    rf.select(a.set)
    out, calls = {}, []
    for seed in range(a.sessions):
        _msgs, facts = rb.build_session(seed)
        out[str(seed)] = {}
        for q in rb.build_queries(seed, facts):
            res = post(a.server, [{"role": "user", "content": ASK.format(q=q["text"])}], SCHEMA, 60)
            try:
                words = [w for w in json.loads(res["content"])["words"] if isinstance(w, str)]
            except (ValueError, KeyError, TypeError):
                words = []
            out[str(seed)][q["id"]] = words
            calls.append(
                {
                    "id": f"{seed}/{q['id']}",
                    "tokens": res["tokens"],
                    "wall_s": res["wall_s"],
                    "prompt": res["prompt_tokens"],
                }
            )
    a.out.write_text(json.dumps(out, ensure_ascii=False))
    Path(str(a.out) + ".calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n")
    print(
        f"{len(calls)} calls, {sum(c['tokens'] for c in calls) / len(calls):.1f} tokens, "
        f"{sum(c['wall_s'] for c in calls) / len(calls):.2f} s per question"
    )


if __name__ == "__main__":
    sys.exit(main())
