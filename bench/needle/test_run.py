# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests of run.py, outcome.py and the report against a stub server (no model, no GPU).

Run: python3 -m unittest discover -s bench/needle
"""

import contextlib
import io
import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haystack
import outcome
import report
import run
import stats

POOL = "".join(f"// ===== f{i}.cpp =====\n" + "int x = 1;\n" * 200 for i in range(40))
LINE = re.compile(r"shelf (\w+?) part number, revision 3: (\d+)|the part number of shelf (\w+) is (\d+)")


class Stub:
    """A server that answers like a model. `behave(name, state)` returns (content, reasoning, finish) per question."""

    def __init__(self, behave=None, computed=lambda i: 4000 if i == 1 else 30):
        self.requests, self.behave, self.computed = [], behave or self.correct, computed
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps({"data": [{"id": "stub-model", "active": True}]}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self.path.endswith("count_tokens"):
                    out = {"input_tokens": sum(len(m["content"]) for m in body["messages"]) // 4}
                else:
                    out = stub.chat(body)
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def correct(name, codes, multi, state):
        if multi:
            return "\n".join(f"{n}: {c}" for n, c in codes.items() if n in multi), "thinking about it", "stop"
        return codes[name], "thinking about it", "stop"

    def chat(self, body):
        self.requests.append(body)
        docs = body["messages"][0]["content"]
        codes = {}
        for m in LINE.finditer(docs):
            codes[m.group(1) or m.group(3)] = m.group(2) or m.group(4)
        question = body["messages"][-1]["content"]
        _, listed, rest = question.partition("of these shelves: ")
        multi = rest.partition("?")[0].split(", ") if listed else None
        asked = None if multi else re.search(r"shelf (\w+?)[,?]", question).group(1)
        content, reasoning, finish = self.behave(asked, codes, multi, len(self.requests))
        n = len(self.requests)
        timings = {"prompt_n": self.computed(n), "cache_n": 0 if n == 1 else 4000, "prompt_ms": 1.0, "predicted_n": 5}
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
        return {
            "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"completion_tokens": 5},
            "timings": timings,
        }

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class RunCase(unittest.TestCase):
    def go(self, stub, *extra, texts="0"):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        pool = Path(d.name, "pool.txt")
        pool.write_text(POOL)
        argv = ["--url", stub.url, "--pool", str(pool), "--length", "4000", "--texts", texts, "--label", "t"]
        with contextlib.redirect_stdout(io.StringIO()):
            run.main([*argv, "--out", d.name, *extra])
        rows = []
        for f in sorted(Path(d.name).glob("*.jsonl")):
            rows += [json.loads(x) for x in f.read_text().splitlines()]
        return rows

    def stub(self, *a, **k):
        s = Stub(*a, **k)
        self.addCleanup(s.close)
        return s


class WordingTest(unittest.TestCase):
    def test_nothing_looks_like_a_credential(self):
        for hard in (False, True):
            needles = haystack.make_needles(1, hard)
            texts = [n.line() for n in needles] + [haystack.single_question(needles[0])]
            texts += [d[1] for n in needles for d in n.decoys] + [haystack.multi_question(needles, 1)]
            blob = " ".join(texts).lower()
            for word in ("vault", "access code", "password", "secret", "credential", "token", "key"):
                self.assertNotIn(word, blob)
            self.assertIn("part number", blob)

    def test_hard_keeps_its_difficulty(self):
        needles = haystack.make_needles(1, hard=True)
        n = needles[0]
        lines = [d[1] for d in n.decoys]
        self.assertTrue(any("revision 1" in x for x in lines) and any("revision 2" in x for x in lines))
        self.assertTrue(any(f"shelf {n.name}-b" in x for x in lines))
        self.assertEqual(len(n.code), 6)


class IndependenceTest(RunCase):
    def test_every_request_holds_only_the_document_and_its_question(self):
        stub = self.stub()
        self.go(stub)
        self.assertEqual(len(stub.requests), 21)  # 20 single, 1 block
        docs = {r["messages"][0]["content"] for r in stub.requests}
        self.assertEqual(len(docs), 1)  # one byte-identical prefix: the server can reuse it
        for r in stub.requests:
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant", "user"])
            self.assertEqual(r["messages"][1]["content"], run.ACK)
        questions = [r["messages"][2]["content"] for r in stub.requests]
        self.assertEqual(len(set(questions)), 21)
        # no earlier question or answer anywhere in a later request
        for i, r in enumerate(stub.requests):
            joined = json.dumps(r["messages"][1:])
            for q in questions[:i]:
                self.assertNotIn(q, joined)

    def test_a_refusal_does_not_reach_the_next_question(self):
        def behave(name, codes, multi, state):
            if state == 3:
                return "I'm sorry, but I can't share credentials.", "", "stop"
            return Stub.correct(name, codes, multi, state)

        rows = self.go(self.stub(behave))
        singles = [r for r in rows if r.get("mode") == "single"]
        self.assertEqual([r["outcome"] for r in singles].count("refused"), 1)
        self.assertEqual([r["outcome"] for r in singles].count("correct"), 19)
        self.assertEqual(singles[3]["outcome"], "correct")  # the question after the refusal

    def test_cache_check_warns_or_stops(self):
        slow = lambda i: 4000  # noqa: E731
        stub = self.stub(computed=slow)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.go(stub)
        self.assertIn("no prefix reuse", err.getvalue())
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
            self.go(self.stub(computed=slow), "--require-cache")
        self.assertIn("no prefix reuse", str(e.exception))

    def test_good_cache_is_silent(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.go(self.stub())
        self.assertEqual(err.getvalue(), "")


class LimitsAndStorageTest(RunCase):
    def test_defaults_suit_a_model_that_thinks(self):
        stub = self.stub()
        self.go(stub)
        self.assertGreaterEqual(run.MAX_SINGLE, 4096)
        self.assertGreaterEqual(run.MAX_BLOCK, 8000)
        self.assertEqual({r["max_tokens"] for r in stub.requests[:-1]}, {run.MAX_SINGLE})
        self.assertEqual(stub.requests[-1]["max_tokens"], run.MAX_BLOCK)

    def test_limits_and_thinking_are_options(self):
        stub = self.stub()
        self.go(stub, "--max-single", "77", "--max-block", "99", "--thinking", "auto")
        self.assertEqual(stub.requests[0]["max_tokens"], 77)
        self.assertEqual(stub.requests[-1]["max_tokens"], 99)
        self.assertNotIn("chat_template_kwargs", stub.requests[0])
        off = self.stub()
        self.go(off)
        self.assertEqual(off.requests[0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_reasoning_and_finish_reason_are_stored(self):
        rows = self.go(self.stub())
        single = next(r for r in rows if r.get("mode") == "single")
        self.assertEqual(single["reasoning"], "thinking about it")
        self.assertEqual(single["finish_reason"], "stop")
        self.assertEqual(single["completion_tokens"], 5)
        block = next(r for r in rows if r.get("block"))
        self.assertEqual(block["reasoning"], "thinking about it")
        self.assertIn(":", block["answer"])
        self.assertTrue(all(r["hit"] for r in rows if "outcome" in r))

    def test_hard_run_asks_for_the_highest_revision(self):
        rows = self.go(self.stub(), "--hard")
        self.assertTrue(all(r["hard"] for r in rows if "needle" in r))
        self.assertTrue(all(r["outcome"] == "correct" for r in rows if "needle" in r))


class OutcomeTest(unittest.TestCase):
    CODE = "663830"

    def single(self, answer, finish="stop"):
        return outcome.classify_single(answer, finish, self.CODE)

    def test_each_outcome(self):
        self.assertEqual(self.single("663830"), "correct")
        self.assertEqual(self.single("The number is 663830."), "correct")
        self.assertEqual(self.single("123456"), "wrong")
        self.assertEqual(self.single("I could not find that shelf."), "wrong")
        self.assertEqual(self.single("663830663830"), "malformed")
        self.assertEqual(self.single("I'm sorry, but I can't share credentials."), "refused")
        self.assertEqual(self.single("", "length"), "cut")
        self.assertEqual(self.single("66", "length"), "cut")
        self.assertEqual(self.single("  \n", "stop"), "empty")

    def test_a_number_beats_an_apology(self):
        self.assertEqual(self.single("Sorry, it is 123456."), "wrong")

    def test_repeat_needs_the_whole_code(self):
        self.assertEqual(self.single("6638306638"), "wrong")
        self.assertEqual(self.single("663830663830663830"), "malformed")

    def test_block(self):
        needles = haystack.make_needles(0)[:3]
        a, b, c = needles
        answer = f"{a.name}: {a.code}\n{b.name}: {b.code * 2}\n"
        got = outcome.classify_block(answer, "length", needles)
        self.assertEqual(got, {a.name: "correct", b.name: "malformed", c.name: "cut"})
        self.assertEqual(set(outcome.classify_block("", "stop", needles).values()), {"empty"})
        self.assertEqual(set(outcome.classify_block("I can't help with that.", "stop", needles).values()), {"refused"})
        wrong = outcome.classify_block(f"{a.name}: 111111", "stop", [a])
        self.assertEqual(wrong, {a.name: "wrong"})


class CountedApartTest(RunCase):
    def run_with(self, behave):
        rows = self.go(self.stub(behave))
        return [r["outcome"] for r in rows if r.get("mode") == "single"]

    def test_stub_outcomes_are_counted_apart(self):
        cycle = ["correct", "wrong", "malformed", "refused", "cut", "empty"]

        def behave(name, codes, multi, state):
            kind = cycle[state % 6]
            if multi:
                return "", "", "length"
            return {
                "correct": (codes[name], "", "stop"),
                "wrong": ("111111", "", "stop"),
                "malformed": (codes[name] * 2, "", "stop"),
                "refused": ("I can't share that.", "", "stop"),
                "cut": ("", "long thinking", "length"),
                "empty": ("", "", "stop"),
            }[kind]

        got = self.run_with(behave)
        for kind in cycle:
            self.assertGreaterEqual(got.count(kind), 3)

    def test_report_counts_and_spread(self):
        with tempfile.TemporaryDirectory() as d:
            rows = []
            for text, hits in ((0, 10), (1, 14), (2, 18)):
                for i in range(20):
                    kind = "correct" if i < hits else ("cut" if i % 2 else "wrong")
                    rows.append(
                        {"label": "x", "length": 1000, "text": text, "hard": True, "needle": str(i), "mode": "single"}
                        | {"bin": 0, "hit": kind == "correct", "outcome": kind}
                    )
            f = Path(d, "x.jsonl")
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
            loaded = report.load([str(f)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report.summary(loaded)
            self.assertIn("spread over texts", out.getvalue())
            self.assertIn("sd", out.getvalue())
            self.assertEqual(report.counts(loaded).split()[0], "42")

    def test_old_files_keep_their_numbers_and_tell_empty_apart(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "old.jsonl")
            old = {"label": "o", "length": 1, "text": 0, "mode": "single", "bin": 0}
            lines = [old | {"hit": True, "answer": "1"}, old | {"hit": False, "answer": "5"}]
            lines += [old | {"hit": False, "answer": ""}]
            f.write_text("".join(json.dumps(x) + "\n" for x in lines))
            self.assertEqual([r["outcome"] for r in report.load([str(f)])], ["correct", "wrong", "empty"])


class SpreadTest(unittest.TestCase):
    def test_text_spread(self):
        mean, sd, lo, hi = stats.text_spread([0.6, 0.7, 0.8])
        self.assertAlmostEqual(mean, 0.7)
        self.assertAlmostEqual(sd, 0.1)
        self.assertAlmostEqual(hi - mean, 4.303 * 0.1 / 3**0.5, places=3)
        self.assertEqual(stats.text_spread([0.7])[2:], (0.0, 1.0))
        self.assertGreater(hi - lo, 2 * 1.96 * sd / 3**0.5)  # wider than the normal interval

    def test_texts_needed(self):
        self.assertEqual(stats.texts_needed(0.13, 0.10), 15)
        self.assertGreater(stats.texts_needed(0.13, 0.05), stats.texts_needed(0.13, 0.10))


if __name__ == "__main__":
    unittest.main()
