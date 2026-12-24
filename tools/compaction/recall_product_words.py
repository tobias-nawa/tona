# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Search words written by the second call of the engine (after the section summary), for the recall bench sessions.

The requests are the engine's own: `sumreq req` calls summary_request_in on a section (the summary call, unchanged by
the words), sent as the engine sends it (strict json_schema, temperature 0, reasoning off, 1024 tokens). The second call
is `sumreq words`: words_request continues that conversation with the summary answer and a short instruction (schema
words_json_schema, kWordsAnswerTokens). `sumreq merge` and `sumreq parse` add the words to the answer and parse it with
the engine's own parser.

Usage: recall_product_words.py --sumreq BIN --probe PROBE --server URL --set 3|4|langs --out DIR [--sessions N]
           [--gold-only N] [--deadline EPOCH] [--sample-file FILE] [--tag SUFFIX]
Output: DIR/words.<set>.w2<tag>.json ({session key: {section index: [word, ...]}}), summary.<set>.w2<tag>.json, and
DIR/calls.<set>.w2<tag>.jsonl (summary call: finish reason, tokens, seconds, answer; "words": the same for the second
call; with the planted values for sections that hold a fact).
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_facts as rf
import recall_words_gen as gen

# 503 means the model is still loading; a load of the biggest model takes minutes
LOAD_WAIT_S = 5
LOAD_WAIT_TRIES = 360
SAMPLE_HEAD = "\nHow the user writes in this session:\n"


def post(url, req, name="ledger_diff", think_off=True):
    body = {
        "model": "default",
        "temperature": 0,
        "max_tokens": req["max_tokens"],
        "messages": req["messages"],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": req["schema"]},
        },
    }
    if think_off:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    r = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    for attempt in range(LOAD_WAIT_TRIES):
        try:
            with urllib.request.urlopen(r, timeout=900) as resp:
                res = json.loads(resp.read())
            break
        except urllib.error.HTTPError as err:
            if err.code != 503 or attempt == LOAD_WAIT_TRIES - 1:
                raise
            time.sleep(LOAD_WAIT_S)  # the model is still loading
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


def run_tool(binary, *args):
    subprocess.run([str(binary), *map(str, args)], check=True)


# The run stops when a quarter of the first answers are cut or broken: the proof is then already there (the words
# line costs the summary) and more calls only burn time. 8 answers is the smallest sample where 2 of them are a quarter.
MIN_CALLS_BEFORE_STOP = 8
MAX_BROKEN_SHARE = 0.25


def valid_json(raw):
    try:
        return isinstance(json.loads(raw), dict)
    except ValueError:
        return False


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sumreq", required=True, type=Path)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--server", required=True)
    ap.add_argument("--set", required=True, choices=("1", "2", "3", "4", "5", "langs"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--gold-only", type=int, default=0, help="only this many sections that hold a planted fact")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument(
        "--sample-file",
        type=Path,
        help="replace the sample of how the user writes in the words call (one line per message)",
    )
    ap.add_argument("--tag", default="", help="suffix of the arm name in the output files")
    return ap.parse_args(argv)


class Run:
    """The calls of one arm: a jsonl file makes a stopped run resumable, and the run stops on broken answers."""

    def __init__(self, a):
        self.a = a
        self.tag = f"{a.set}.w2{a.tag}"
        self.calls = a.out / f"calls.{self.tag}.jsonl"
        self.done = {}
        self.broken = self.made = 0
        if self.calls.exists():
            for line in self.calls.read_text().splitlines():
                rec = json.loads(line)
                self.done[rec["id"]] = rec

    def requests(self, key, msgs, secs):
        a = self.a
        mfile, sfile, rfile = a.out / "m.json", a.out / "s.json", a.out / "r.json"
        mfile.write_text(json.dumps(msgs))
        sfile.write_text(json.dumps([[s["first"], s["last"]] for s in secs]))
        run_tool(a.sumreq, "req", mfile, sfile, rfile)
        reqs = json.loads(rfile.read_text())
        return reqs

    def ask(self, cid, req, values):
        """0: done, 4: stage deadline, 5: too many broken answers."""
        a = self.a
        if time.time() > a.deadline > 0:
            print("deadline reached; the output so far is kept", file=sys.stderr)
            return 4
        rec = {"id": cid, **post(a.server, req), "values": values}
        if not valid_json(rec["content"]):
            rec["retry"] = self.retry_call(req)  # the engine asks again for the summary text alone
            if valid_json(rec["retry"]["content"]):
                rec["content_cut"], rec["content"] = rec["content"], rec["retry"]["content"]
        if valid_json(rec["content"]):
            rec["words"] = self.words_call(cid, req, rec["content"])
        self.done[cid] = rec
        self.broken += not valid_json(rec["content"])
        self.made += 1
        if self.made >= MIN_CALLS_BEFORE_STOP and self.broken > self.made * MAX_BROKEN_SHARE:
            print(f"STOP: {self.broken} of {self.made} answers are not whole JSON", file=sys.stderr)
            return 5
        with self.calls.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return 0

    def retry_call(self, req):
        """The retry after a cut or broken summary answer (summary_only_request of the engine)."""
        a = self.a
        (a.out / "wq.json").write_text(json.dumps([req]))
        run_tool(a.sumreq, "retry", a.out / "wq.json", a.out / "wq.json", a.out / "wr.json")
        return post(a.server, json.loads((a.out / "wr.json").read_text())[0], name="section_summary")

    def words_call(self, cid, req, answer):
        """The second call: the summary conversation goes on (words_request of the engine)."""
        a = self.a
        (a.out / "wq.json").write_text(json.dumps([req]))
        (a.out / "wa.json").write_text(json.dumps([answer]))
        extra = [str(a.sample_file)] if a.sample_file else []
        run_tool(a.sumreq, "words", a.out / "wq.json", a.out / "wa.json", a.out / "wr.json", *extra)
        wreq = json.loads((a.out / "wr.json").read_text())[0]
        return post(a.server, wreq, name="search_words")

    def parsed(self, key, n_secs, words, summaries):
        """The engine's own parse of the answers of one session."""
        ids = [f"{key}/{i}" for i in range(n_secs) if f"{key}/{i}" in self.done]
        if not ids:
            return
        a = self.a
        (a.out / "a.json").write_text(json.dumps([self.done[i]["content"] for i in ids]))
        (a.out / "w.json").write_text(json.dumps([self.done[i].get("words", {}).get("content") for i in ids]))
        run_tool(a.sumreq, "merge", a.out / "a.json", a.out / "w.json", a.out / "am.json")
        run_tool(a.sumreq, "parse", a.out / "am.json", a.out / "p.json")
        for cid, p in zip(ids, json.loads((a.out / "p.json").read_text()), strict=True):
            idx = cid.split("/")[1]
            words[key][idx] = p["words"]
            summaries[key][idx] = [p["summary"]] if p["summary"] else []
            self.done[cid]["parsed"], self.done[cid]["summary"] = p["parsed"], p["summary"]
        print(f"{self.tag} {key}: {len(ids)} sections", flush=True)

    def save(self, words, summaries):
        a = self.a
        (a.out / f"words.{self.tag}.json").write_text(json.dumps(words, ensure_ascii=False))
        (a.out / f"summary.{self.tag}.json").write_text(json.dumps(summaries, ensure_ascii=False))
        self.calls.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.done.values()))


def planted_values(sec, facts):
    return [rf.fact(p["fact"])["value"].lower() for p in facts if sec["first"] <= p["at"] < sec["last"]]


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    run = Run(a)
    words, summaries = {}, {}
    gold_left = a.gold_only
    for key, msgs in gen.session_set(a.set, a.sessions).items():
        words[key], summaries[key] = {}, {}
        secs = gen.sections_of(a.probe, msgs, a.out)
        gold = gen.gold_sections(a.set, int(key), secs) if a.gold_only and a.set != "langs" else None
        facts = []
        if a.set != "langs":
            rf.select(a.set)
            facts = rb.build_session(int(key))[1]
        for idx, (sec, req) in enumerate(zip(secs, run.requests(key, msgs, secs), strict=True)):
            if gold is not None and (idx not in gold or gold_left <= 0):
                continue
            gold_left -= 1 if gold is not None else 0
            cid = f"{key}/{idx}"
            if cid not in run.done and (code := run.ask(cid, req, planted_values(sec, facts))):
                return code
        run.parsed(key, len(secs), words, summaries)
    run.save(words, summaries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
