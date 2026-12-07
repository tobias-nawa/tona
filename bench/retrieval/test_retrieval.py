# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests of the retrieval yardstick: chunking, lexical arms, metrics, query generation on a throwaway repository."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_queries
import paraphrase
import purge_probe
import rcorpus
import rlexical
import rmetrics


def test_chunks_respect_the_budget_and_cover_every_line():
    text = "\n".join(f"line {i} has five tokens" for i in range(40))
    chunks = rcorpus.chunk_text(text, target=30, overlap=6)
    assert len(chunks) > 1
    assert all(rcorpus.count_pieces(c) <= 30 for c in chunks)
    joined = "\n".join(chunks)
    assert all(f"line {i} " in joined for i in range(40))


def test_chunks_overlap_by_whole_lines():
    text = "\n".join(f"w{i} a b c" for i in range(20))
    first, second = rcorpus.chunk_text(text, target=40, overlap=8)[:2]
    assert first.splitlines()[-1] in second.splitlines()


def test_one_long_line_is_cut_into_pieces_of_about_the_target():
    line = "x " * 300
    chunks = rcorpus.chunk_text("short\n" + line + "\nshort again", target=20, overlap=0)
    assert max(len(c.split()) for c in chunks) <= 40
    assert sum(len(c.split()) for c in chunks) >= 300


def test_terms_split_identifiers_and_keep_the_whole():
    got = rlexical.terms("kAttnWmma_v2 RE-2026-0042")
    assert {"attn", "wmma", "v", "2", "kattnwmma_v2", "re", "2026", "0042"} <= set(got)


def test_bm25_puts_the_rare_term_first():
    chunks = ["common words everywhere", "common words and the rare zebra", "other common text"]
    bm = rlexical.Bm25(chunks, ["a.txt", "b.txt", "c.txt"])
    assert bm.rank_files("zebra common")[0] == "b.txt"
    rare = rlexical.Bm25(["alpha beta", "alpha gamma", "alpha delta", "beta zeta"], ["a", "b", "c", "d"])
    assert rare.rank_files("alpha zeta")[0] == "d"


def test_grep_matches_substrings_and_ranks_by_distinct_terms():
    grep = rlexical.Grep({"a.py": "def attn_wmma(): pass", "b.py": "attn only", "c.py": "nothing here"})
    assert grep.rank_files("wmma attn kernel")[:2] == ["a.py", "b.py"]
    assert grep.rank_files("wmma attn", rare=1)[0] == "a.py"


def test_fts5_keeps_identifiers_whole_and_survives_query_syntax(tmp_path):
    owners = ["inv.txt", "other.txt"]
    for tokenizer in ("trigram", "porter unicode61 remove_diacritics 2"):
        index = rlexical.Fts5(
            str(tmp_path / "t.db"), ["invoice RE-2026-0042 paid", "invoice RE-2026-0043 open"], owners, tokenizer
        )
        if tokenizer == "trigram":
            assert index.rank_files('"RE-2026-0042"', "and") == ["inv.txt"]
        assert index.rank_files('say "NEAR(" and * -x:y', "or") is not None
        assert index.rank_files("RE-2026-0042.", "or")[0] == "inv.txt"


def test_metrics_values():
    one = rmetrics.per_query(["x", "a", "y"], {"a"})
    assert one == {"hit5": 1.0, "hit10": 1.0, "mrr10": 0.5, "ndcg10": pytest.approx(1 / 1.5849625, rel=1e-4)}
    assert rmetrics.per_query(["x"] * 12 + ["a"], {"a"})["hit10"] == 0.0
    diff, lo, hi = rmetrics.paired_bootstrap([0.0] * 50, [1.0] * 50)
    assert diff == 1.0 and lo == hi == 1.0
    assert rmetrics.discordant([1.0, 0.0, 1.0], [0.0, 0.0, 1.0]) == (1, 0)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def run(*cmd):
        subprocess.run(["git", "-C", str(tmp_path), *cmd], check=True, capture_output=True)

    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (tmp_path / "docs").mkdir()
    (tmp_path / "base.txt").write_text("base\n")
    run("add", ".")
    run("commit", "-qm", "feat(core): start the project (#1)")
    (tmp_path / "engine.cpp").write_text(
        "// Rotate the ring buffer by one slot and wrap at the end of the array.\n"
        "int rotate_ring(int n) {\n  n += 1;\n  return n;\n}\n"
    )
    (tmp_path / "tool.py").write_text(
        'def parse_spec(x):\n    """Parse the specification string into fields for the loader."""\n'
        "    y = x\n    return y\n"
    )
    (tmp_path / "svc.go").write_text(
        "// Serve answers requests from the local cache before asking upstream servers.\nfunc ServeCache() {\n}\n"
    )
    (tmp_path / "docs/guide.md").write_text(
        "# Guide\n\n## How the ring buffer wraps\n\ntext\n\n```\n# not a heading\n```\n"
    )
    run("add", ".")
    run("commit", "-qm", "feat(engine): add the ring buffer rotation (#2)")
    (tmp_path / "engine.cpp").write_text((tmp_path / "engine.cpp").read_text() + "\n")
    run("add", ".")
    run("commit", "-qm", "style: format engine.cpp (#3)")
    for i in range(6):
        (tmp_path / f"many{i}.txt").write_text(f"{i}\n")
    run("add", ".")
    run("commit", "-qm", "fix(all): touch six files at once (#4)")
    (tmp_path / "base.txt").write_text("base\nmore\n")
    run("add", ".")
    run("commit", "-qm", "refactor(core): format the output of the loader (#5)")
    monkeypatch.setattr(rcorpus, "ROOT", tmp_path)
    return tmp_path


def test_commit_queries_filter_prefix_formatting_and_size(repo):
    texts = rcorpus.load_corpus(rcorpus.resolve("main"))
    queries = make_queries.commit_queries(rcorpus.resolve("main"), texts)
    assert [q["query"] for q in queries] == ["add the ring buffer rotation", "start the project"]
    ring = next(q for q in queries if q["query"].startswith("add"))
    assert ring["answers"] == ["docs/guide.md", "engine.cpp", "svc.go", "tool.py"]


def test_symbol_and_heading_queries(repo):
    queries, _ = make_queries.build("main", {})
    by = {(q["kind"], q["source"]): q for q in queries}
    assert by["symbol-name", "rotate_ring"]["answers"] == ["engine.cpp"]
    assert by["symbol-doc", "rotate_ring"]["query"].startswith("Rotate the ring buffer")
    assert by["symbol-doc", "parse_spec"]["answers"] == ["tool.py"]
    assert by["symbol-doc", "ServeCache"]["answers"] == ["svc.go"]
    assert ("heading", "How the ring buffer wraps") in by
    assert not any(q["source"] == "not a heading" for q in queries)


def test_split_rule_is_one_in_five_by_hash():
    assert make_queries.split_of("000000000000") == "holdout"
    assert make_queries.split_of("000000010000") == "dev"


def test_generation_is_reproducible_and_splits_by_id(repo):
    first, _ = make_queries.build("main", {})
    second, _ = make_queries.build("main", {})
    assert json.dumps(first) == json.dumps(second)
    assert {q["split"] for q in first} <= {"dev", "holdout"}
    assert all(make_queries.split_of(q["id"]) == q["split"] for q in first)


def test_paraphrase_replaces_the_text_and_updates_overlap(repo):
    plain, _ = make_queries.build("main", {})
    target = next(q for q in plain if q["kind"] == "symbol-doc" and q["source"] == "parse_spec")
    changed, _ = make_queries.build("main", {target["id"]: "completely unrelated words here"})
    after = next(q for q in changed if q["id"] == target["id"])
    assert after["query"] == "completely unrelated words here" and after["overlap"] < target["overlap"]


def test_purge_probe_counts_bytes(tmp_path):
    (tmp_path / "x.db").write_bytes(b"abc zqxjvkwpl abc")
    assert purge_probe.count(tmp_path / "x.db", b"zqxjvkwpl")["db"] == 1
    assert purge_probe.count(tmp_path / "x.db", b"zqxjvkwpl")["wal"] == 0


def test_distinctive_terms_put_rare_terms_first():
    texts = {"a": "common common common zebra", "b": "common apple", "c": "common pear", "d": "common plum"}
    assert paraphrase.distinctive(texts)["a"][0] == "zebra"


def test_overlap_counts_the_share_and_the_strict_hit():
    dist = {"a.md": ["zebra", "stripe", "pattern"] + [f"w{i}" for i in range(27)]}
    assert paraphrase.overlap_of("zebra stripe pattern lines", ["a.md"], dist) == (0.75, True)
    assert paraphrase.overlap_of("something unrelated here", ["a.md"], dist) == (0.0, False)
    assert paraphrase.overlap_of("the and of", ["a.md"], dist) == (1.0, True)  # nothing to judge: dropped


def test_quantiles_of_a_list():
    q = paraphrase.quantiles([0.0, 0.1, 0.2, 0.3, 0.4])
    assert q["n"] == 5 and q["p50"] == 0.2 and q["max"] == 0.4


def test_python_defs_split_docstring_from_body():
    text = 'def f(x):\n    """Say what f does in a sentence."""\n    if x:\n        return 1\n    return 2\n'
    (d,) = paraphrase.python_defs("m.py", text)
    assert d["doc"] == "Say what f does in a sentence." and "Say what" not in "\n".join(d["body"][1:])
    assert d["body"][0].startswith("def f") and any("return 2" in line for line in d["body"])


def test_native_defs_end_at_the_closing_brace():
    text = "// Count the live slots.\nint count_slots(int n) {\n  if (n) return 1;\n  return 0;\n}\nint other;\n"
    (d,) = paraphrase.native_defs("a.cpp", text)
    assert d["name"] == "count_slots" and d["doc"] == "Count the live slots." and d["body"][-1] == "}"


def test_headings_end_at_the_next_heading_of_the_same_level():
    text = (
        "# Top title here\n\n## First section title\nbody one\n### Deeper title text\nmore\n"
        "## Second section title\nbody two\n"
    )
    found = paraphrase.headings({"docs/x.md": text})
    assert "body one" in found["First section title"]["body"] and "more" in found["First section title"]["body"]
    assert "body two" not in found["First section title"]["body"]


def test_sampling_is_reproducible_and_a_later_round_skips_earlier_ids(repo, monkeypatch):
    monkeypatch.setattr(paraphrase, "PER_CLASS", 2)
    texts = rcorpus.load_corpus(rcorpus.resolve("main"))
    first = paraphrase.sample_items(texts, set(), "")
    assert first == paraphrase.sample_items(texts, set(), "")
    again = paraphrase.sample_items(texts, {i["id"] for i in first}, "-r2")
    assert not {i["id"] for i in first} & {i["id"] for i in again}


def test_assemble_drops_symbol_names_and_overlap(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(paraphrase, "PER_CLASS", 5)
    raw, out = tmp_path / "raw", tmp_path / "out"
    cmd = type("A", (), {"rev": "main", "out": raw, "round": 2})
    paraphrase.cmd_items(cmd)
    items = json.loads((raw / "items.json").read_text())["items"]
    names = {i["source"]: i["id"] for i in items}
    assert {"rotate_ring", "parse_spec"} <= set(names)
    (raw / "out-00.json").write_text(
        json.dumps(
            {
                names["rotate_ring"]: "how do we call rotate_ring on a buffer",
                names["parse_spec"]: "convert raw input to structured values",
            }
        )
    )
    args = type("A", (), {"rev": "main", "raw": raw, "out": out, "originals": None})
    paraphrase.cmd_assemble(args)
    kept = [json.loads(line) for line in (out / "paraphrase-queries.jsonl").read_text().splitlines()]
    assert [q["source"] for q in kept] == ["parse_spec"]


def test_drop_reason_order_and_limits():
    item = {"kind": "behaviour", "source": "Rotate_Ring"}
    assert paraphrase.drop_reason(item, "where is rotate_ring called", 0.0, False) == "contains the symbol name"
    assert paraphrase.drop_reason(item, "where is it called", 0.0, True) == "strict term"
    assert paraphrase.drop_reason(item, "where is it called", paraphrase.MAX_OVERLAP + 0.01, False) == "overlap"
    assert paraphrase.drop_reason(item, "where is it called", paraphrase.MAX_OVERLAP, False) == ""
    assert paraphrase.drop_reason({"kind": "heading-para", "source": "where"}, "where is it", 0.0, False) == ""


def test_fusion_weight_shifts_the_winner():
    import dense_arms

    assert dense_arms.fuse([["a"], ["c"]], [1.0, 3.0])[0] == "c"
    assert dense_arms.fuse([["a"], ["c"]], [3.0, 1.0])[0] == "a"


def test_router_tells_questions_from_fragments():
    import dense_arms

    assert dense_arms.is_question("How does the scanner cache searches?")
    assert dense_arms.is_question("the scanner caches searches?")
    assert not dense_arms.is_question("row_q8_round")
    assert not dense_arms.is_question("Delta is one piece of the answer.")
