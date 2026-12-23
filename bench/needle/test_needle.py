# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests of the pure parts (no server, no GPU).

Run: python3 -m unittest discover -s bench/needle
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus
import haystack
import run
import stats

POOL = "".join(f"// ===== f{i}.cpp =====\n" + "int x = 1;\n" * 200 for i in range(40))


class HaystackTest(unittest.TestCase):
    def test_split_pool_keeps_every_character(self):
        units = haystack.split_pool(POOL)
        self.assertEqual(len(units), 40)
        self.assertEqual("".join(units), POOL)

    def test_needles_are_deterministic_and_balanced(self):
        a, b = haystack.make_needles(3), haystack.make_needles(3)
        self.assertEqual(a, b)
        self.assertNotEqual(a, haystack.make_needles(4))
        self.assertEqual(len(a), len(haystack.BINS) * haystack.NEEDLES_PER_BIN)
        self.assertEqual(len({n.name for n in a}), len(a))
        self.assertEqual(len({n.code for n in a}), len(a))
        self.assertEqual([n.frac for n in a], sorted(n.frac for n in a))
        for bin_no, (lo, hi) in enumerate(haystack.BINS):
            in_bin = [n for n in a if n.bin == bin_no]
            self.assertTrue(all(lo <= n.frac <= hi for n in in_bin))
            self.assertEqual(sum(n.mode == "single" for n in in_bin), haystack.NEEDLES_PER_BIN // 2)

    def test_document_has_every_needle_at_its_depth(self):
        needles = haystack.make_needles(1)
        doc = haystack.build_document(haystack.split_pool(POOL), 1, 60_000, needles)
        for n in needles:
            at = doc.find(n.line())
            self.assertGreater(at, -1)
            self.assertAlmostEqual(at / len(doc), n.frac, delta=0.02)

    def test_hard_document_has_decoys_and_the_current_question(self):
        needles = haystack.make_needles(1, hard=True)
        self.assertEqual([n.code for n in needles], [n.code for n in haystack.make_needles(1)])
        doc = haystack.build_document(haystack.split_pool(POOL), 1, 60_000, needles)
        for n in needles:
            self.assertIn(n.line(), doc)
            self.assertEqual(len(n.decoys), 3)
            self.assertTrue(all(line in doc for _, line in n.decoys))
        self.assertIn("highest revision", haystack.single_question(needles[0]))
        self.assertIn("current", haystack.multi_question(needles, 1))

    def test_texts_differ(self):
        units = haystack.split_pool(POOL)
        self.assertNotEqual(
            haystack.build_document(units, 1, 30_000, []), haystack.build_document(units, 2, 30_000, [])
        )

    def test_parse_multi(self):
        got = haystack.parse_multi("amber: 123456\n- **basalt**: `654321`\nCobalt = 111111\nnone: 12345\n")
        self.assertEqual(got, {"amber": "123456", "basalt": "654321", "cobalt": "111111"})

    def test_multi_question_names_all(self):
        needles = haystack.make_needles(2)
        q = haystack.multi_question(needles, 2)
        self.assertTrue(all(n.name in q for n in needles))


class CorpusTest(unittest.TestCase):
    def test_glob_of_the_folder_writes_nothing(self):
        # `corpus.py bench/needle/*.py` once emptied haystack.py (#52)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "haystack.py")
            src.write_text("x = 1\n")
            other = Path(d, "report.py")
            other.write_text("y = 2\n")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(corpus.main([str(src), str(other)]), 2)
                self.assertEqual(corpus.main([str(src), str(other), "--force"]), 2)
            self.assertEqual(src.read_text(), "x = 1\n")

    def test_checks(self):
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d, "pool.txt")
            self.assertIsNone(corpus.check_args(pool, [d], False))
            self.assertIn("directory", corpus.check_args(pool, [str(Path(d, "nope"))], False))
            pool.write_text("old")
            self.assertIn("--force", corpus.check_args(pool, [d], False))
            self.assertIsNone(corpus.check_args(pool, [d], True))

    def test_writes_a_pool_from_a_tree(self):
        with tempfile.TemporaryDirectory() as d:
            tree = Path(d, "src")
            tree.mkdir()
            Path(tree, "a.cpp").write_text("int a = 1;\n" * 60)
            out = Path(d, "pool.txt")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(corpus.main([str(out), str(tree)]), 0)
            self.assertEqual(len(haystack.split_pool(out.read_text())), 1)

    def test_help_exits_cleanly(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:
            corpus.main(["--help"])
        self.assertEqual(e.exception.code, 0)


class StatsTest(unittest.TestCase):
    def test_mcnemar(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(stats.mcnemar_exact(5, 5), 1.0)

    def test_paired_diff(self):
        d, lo, hi = stats.paired_diff(2, 12, 100)
        self.assertAlmostEqual(d, 0.10)
        self.assertLess(lo, d)
        self.assertGreater(lo, 0)
        self.assertGreater(hi, d)

    def test_pairs_needed_matches_a_known_value(self):
        # Connor (1987): psi 0.25, d 0.15, alpha 0.05, power 0.8 gives about 85 pairs
        self.assertIn(stats.pairs_needed(0.25, 0.15), range(83, 88))
        self.assertAlmostEqual(stats.detectable(0.25, stats.pairs_needed(0.25, 0.15)), 0.15, delta=0.005)

    def test_wilson(self):
        lo, hi = stats.wilson(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        self.assertEqual(stats.wilson(0, 0), (0.0, 1.0))


class ModelNameTest(unittest.TestCase):
    def test_takes_the_active_model_of_a_server_that_knows_several(self):
        body = {
            "data": [
                {"id": "a", "loaded": False},
                {"id": "b", "loaded": True, "active": True},
                {"id": "c", "loaded": True},
            ]
        }

        class Reply(io.StringIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        run._MODEL.clear()
        real = run.urllib.request.urlopen
        run.urllib.request.urlopen = lambda url, timeout=0: Reply(json.dumps(body))
        try:
            self.assertEqual(run.model_name("http://x"), "b")
        finally:
            run.urllib.request.urlopen = real
            run._MODEL.clear()


if __name__ == "__main__":
    unittest.main()
