# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests of the page-reading harness without model and GPU: mock replay, the scorer, the HTTP path against a stub of
POST /v1/ocr that replays recorded answers, and the model-file handling.

Run: python3 -m unittest discover -s bench/ocr
"""

import base64
import contextlib
import hashlib
import html
import io
import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pages
import report
import run
import score
import serve


class Stub(BaseHTTPRequestHandler):
    """Answers like the route: the recorded answer of the page whose image arrives, 503 for ids in `down`."""

    by_hash, down = {}, set()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        png = base64.b64decode(body["image"].split(",", 1)[1])
        pid = self.by_hash[hashlib.sha256(png).hexdigest()]
        if pid in self.down:
            data, code = {"error": {"message": "No model for reading documents is installed."}}, 503
        else:
            data, code = {**run.load_recorded()[pid], "language_seen": body["language"]}, 200
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


class MockRun(unittest.TestCase):
    def test_recorded_answers_reproduce_the_comparison_run(self):
        pages, rec = run.load_pages(), run.load_recorded()
        self.assertEqual(len(pages), 40)
        self.assertIn("\u00a0", "".join(p["text"] for p in pages))  # restored from <nbsp>
        self.assertNotIn(run.NBSP, "".join(p["text"] for p in pages))
        answers, failed = run.collect(pages, lambda p: (200, rec[p["id"]], ""))
        rows = run.evaluate(pages, answers, rec)
        s = report.summarize(rows)
        self.assertEqual(failed, [])
        self.assertAlmostEqual(100 * s["cer_mean"], 0.9875, places=3)  # 1.0% of the table of RESULT.md
        self.assertEqual(s["type_f1_mean"], 1.0)

    def test_main_writes_answers_and_report(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(["--mock", "--out", d, "--only", "s1-03-b-de"]), 0)
            self.assertTrue((Path(d) / "mock" / "answers" / "s1-03-b-de.json").is_file())
            data = json.loads((Path(d) / "mock" / "report.json").read_text())
            self.assertEqual(data["summary"]["pages"], 1)
            self.assertNotIn("seconds", json.dumps(data))

    def test_arguments_are_checked(self):
        for argv in ([], ["--mock", "--url", "http://127.0.0.1:9"], ["--mock", "m"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.parse_args(argv)
        with self.assertRaises(SystemExit):
            run.main(["--url", "http://127.0.0.1:8662"])
        with self.assertRaises(SystemExit):
            run.main(["--mock", "--only", "nope"])


class Pages(unittest.TestCase):
    def test_every_word_of_the_ground_truth_is_on_its_rendered_page(self):
        for gt in run.load_pages():
            body, _ = make_pages.BUILDERS[gt["cat"]](gt)
            shown = set(html.unescape(re.sub(r"<[^>]+>", " ", body)).split())
            self.assertEqual(set(gt["text"].split()) - shown, set(), gt["id"])


class Scorer(unittest.TestCase):
    def test_plain_edit_distance_equals_the_library(self):
        cases = [
            ("kitten", "sitting"),
            ("", "abc"),
            ("Stra\u00dfe", "Strasse"),
            ("abc", "abc"),
            ("a" * 40, "b" * 35 + "a"),
        ]
        for a, b in cases:
            with mock.patch.object(score, "_Lev", None):
                plain = score.edit_distance(a, b)
            self.assertEqual(plain, score.edit_distance(a, b))
        with mock.patch.object(score, "_Lev", None):
            self.assertEqual(score.edit_distance("kitten", "sitting"), 3)

    def test_markup_and_spacing_do_not_count_as_errors(self):
        gt = {"id": "x", "cat": "a", "lang": "de", "text": "Eine Zeile\nZweite Zeile"}
        r = score.score_answer(gt, "# Eine   Zeile\n\n**Zweite** Zeile  ")
        self.assertEqual(r["cer"], 0.0)
        self.assertGreater(score.score_answer(gt, "Eine Zeile Zweite Zeilen")["cer"], 0)

    def test_type_agreement(self):
        ref = [{"type": t} for t in ("title", "text", "table")]
        self.assertEqual(report.type_agreement(ref, [{"type": t} for t in ("title", "text", "table")])["type_f1"], 1.0)
        r = report.type_agreement(ref, [{"type": "text"}, {"type": "table"}])
        self.assertAlmostEqual(r["type_recall"], 2 / 3)
        self.assertAlmostEqual(r["type_f1"], 0.8)
        self.assertEqual(report.type_agreement([], [])["type_f1"], 1.0)


class LiveRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pages = [dict(p) for p in run.load_pages()[:3]]
        Stub.by_hash, Stub.down = {}, set()
        for p in self.pages:  # stand-in images: the stub knows which page a hash belongs to
            png = f"fake image of {p['id']}".encode()
            (Path(self.tmp.name) / f"{p['id']}.png").write_bytes(png)
            p["sha256"] = hashlib.sha256(png).hexdigest()
            Stub.by_hash[p["sha256"]] = p["id"]
        self.httpd = HTTPServer(("127.0.0.1", serve.free_port()), Stub)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        patch = mock.patch.object(run, "load_pages", lambda: self.pages)
        patch.start()
        self.addCleanup(patch.stop)

    def argv(self, *extra):
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        return ["--url", url, "--pages", self.tmp.name, "--out", self.tmp.name, "--timeout", "10", *extra]

    def test_pages_go_through_http_and_score_like_the_mock(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(self.argv()), 0)
        data = json.loads((Path(self.tmp.name) / "server" / "report.json").read_text())
        self.assertEqual([r["id"] for r in data["pages"]], [p["id"] for p in self.pages])
        self.assertEqual(data["failed"], [])
        with contextlib.redirect_stdout(io.StringIO()):
            run.main(["--mock", "--out", self.tmp.name, "--only", ",".join(p["id"] for p in self.pages)])
        mocked = json.loads((Path(self.tmp.name) / "mock" / "report.json").read_text())
        self.assertEqual(data["pages"], mocked["pages"])

    def test_a_refused_page_is_reported_and_fails_the_run(self):
        Stub.down = {self.pages[1]["id"]}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(self.argv()), 1)
        data = json.loads((Path(self.tmp.name) / "server" / "report.json").read_text())
        self.assertEqual(data["summary"]["pages"], 2)
        self.assertEqual(data["failed"][0]["status"], 503)
        self.assertIn("No model", data["failed"][0]["error"])

    def test_an_image_that_is_not_the_page_set_is_refused(self):
        (Path(self.tmp.name) / f"{self.pages[0]['id']}.png").write_bytes(b"other")
        with self.assertRaises(SystemExit) as e:
            run.main(self.argv())
        self.assertIn("sha256", str(e.exception))


class ModelFiles(unittest.TestCase):
    def test_text_file_replaces_the_text_model_and_keeps_the_projector(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for n in ("m.Q8_0.gguf", "m.F16.gguf", "m.mmproj-f16.gguf"):
                (d / n).write_bytes(b"x")
            self.assertEqual(serve.find_model_files(d, None)[0].name, "m.Q8_0.gguf")  # the offer's quantization
            self.assertEqual(serve.find_model_files(d, None, "f16")[0].name, "m.F16.gguf")
            with self.assertRaises(SystemExit):  # a quantization the folder does not have
                serve.find_model_files(d, None, "Q4_K_M")
            text, proj = serve.find_model_files(d, d / "m.F16.gguf")
            self.assertEqual((text.name, proj.name), ("m.F16.gguf", "m.mmproj-f16.gguf"))
            text, proj = serve.find_model_files(d / "m.Q8_0.gguf", None)
            self.assertEqual(text.name, "m.Q8_0.gguf")
            models = serve.link_models(d / "work", text, proj)
            link = models / serve.MODEL_ID / serve.TEXT_NAME
            self.assertFalse(link.is_symlink())  # the engine refuses a symlink out of its models folder
            self.assertTrue(link.samefile(text))
            serve.link_models(d / "work", d / "m.F16.gguf", proj)  # a second run replaces the link
            self.assertTrue(link.samefile(d / "m.F16.gguf"))

    def test_a_relative_text_file_is_found_from_the_repository(self):
        rel = "bench/ocr/serve.py"  # exists below the repository whatever the current directory is
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
            self.assertEqual(serve.in_repo(rel), (serve.REPO / rel).resolve())
            (Path(d) / "here.gguf").write_bytes(b"x")
            self.assertEqual(serve.in_repo("here.gguf"), (Path(d) / "here.gguf").resolve())

    def test_free_port_avoids_the_ports_of_other_servers(self):
        for _ in range(50):
            self.assertNotIn(serve.free_port(), serve.NEVER_PORTS)


if __name__ == "__main__":
    unittest.main()
