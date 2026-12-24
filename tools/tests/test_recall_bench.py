# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests of the recall bench generator and scorer (tools/compaction/recall_bench.py); no probe binary needed."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

COMP_DIR = Path(__file__).resolve().parents[1] / "compaction"
sys.path.insert(0, str(COMP_DIR))

import recall_bench as rb  # noqa: E402
import recall_facts as rf  # noqa: E402


def text_of(m):
    return m["content"] + json.dumps(m["calls"])


def test_session_is_deterministic_and_the_fact_stands_where_the_label_says():
    msgs, facts = rb.build_session(3)
    assert (msgs, facts) == rb.build_session(3)
    assert len(facts) == 10
    for p in facts:
        f = rf.fact(p["fact"])
        if p["lang"] == "en":
            assert f["value"] in text_of(msgs[p["at"]])
        else:
            assert f["thing_de"] in text_of(msgs[p["at"]])
    assert {p["placement"] for p in facts} == {"user", "tool", "decision"}
    assert all(p["placement"] != "tool" for p in facts if p["lang"] == "de")


def test_no_fact_stands_in_the_last_sections():
    msgs, facts = rb.build_session(1)
    last_user = [i for i, m in enumerate(msgs) if m["role"] == "user"][-3]
    assert all(p["at"] < last_user for p in facts)


def test_every_kind_has_a_query_and_the_none_kinds_have_no_gold():
    _, facts = rb.build_session(0)
    qs = rb.build_queries(0, facts)
    kinds = {q["kind"] for q in qs}
    assert set(rb.KINDS) <= kinds
    assert all(q["gold"] is None for q in qs if q["kind"].startswith("none"))
    assert all(q["gold"] is not None for q in qs if not q["kind"].startswith("none"))
    other = next(q for q in qs if q["kind"] == "other/ask")
    f = rf.fact(int(other["id"].split("-")[-1]))
    assert f["thing"] not in other["text"] and f["subj"] not in other["text"]  # other words, not the same


def test_inflected_and_german_questions():
    f = rf.fact(0)
    assert "retry limits" in rf.question(f, "inflect", "ask") and "invoice exports" in rf.question(f, "inflect", "ask")
    assert rf.plural("lifetime") == "lifetimes" and rf.plural("duplicate policy") == "duplicate policies"
    assert rf.plural("api key address") == "api key addresses"
    assert "Rechnungsexport" in rf.question(f, "xlang_de", "task")


def test_scoring_counts_hits_misses_and_false_alarms():
    qs = [
        {"id": "a", "kind": "same/ask", "gold": 10},
        {"id": "b", "kind": "same/ask", "gold": 10},
        {"id": "c", "kind": "same/ask", "gold": 10},
        {"id": "d", "kind": "none/new", "gold": None},
    ]
    sec = lambda lo, hi: {"first": lo, "last": hi}  # noqa: E731
    res = {
        "queries": [
            {"id": "a", "taken": [sec(8, 12)], "ranked": [sec(8, 12)], "tokens": 100},
            {"id": "b", "taken": [sec(0, 3), sec(9, 11)], "ranked": [sec(0, 3), sec(9, 11)], "tokens": 200},
            {"id": "c", "taken": [], "ranked": [], "tokens": 0},
            {"id": "d", "taken": [sec(0, 3)], "ranked": [sec(0, 3)], "tokens": 50},
        ]
    }
    relaxed = {"queries": [{"id": i, "ranked": [sec(8, 12)]} for i in "abcd"]}
    rows = {r["id"]: r for r in rb.score_session(qs, res, relaxed)}
    assert rows["a"]["hit1"] and rows["a"]["hit3"]
    assert not rows["b"]["hit1"] and rows["b"]["hit3"]
    assert not rows["c"]["hit3"] and rows["c"]["miss"] == "below threshold"
    assert rows["d"]["false_alarm"] and rows["d"]["tokens"] == 50


def test_why_missed_tells_the_three_causes_apart():
    sec = {"first": 5, "last": 9}
    assert rb.why_missed({"ranked": []}, {"ranked": []}, 6) == "no shared word"
    assert rb.why_missed({"ranked": []}, {"ranked": [sec]}, 6) == "below threshold"
    assert rb.why_missed({"ranked": [sec]}, {"ranked": [sec]}, 6) == "outranked or over budget"


def test_wilson_interval():
    lo, hi = rb.wilson(8, 10)
    assert lo < 0.8 < hi
    assert rb.wilson(0, 0) == (0.0, 1.0)
    assert rb.wilson(0, 10)[0] == 0.0


PROBE = Path(__file__).resolve().parents[2] / "work" / "build" / "probe" / "tona-recall-probe"


@pytest.mark.skipif(not PROBE.exists(), reason="tona-recall-probe is not built")
def test_probe_finds_a_planted_fact(tmp_path):
    msgs, facts = rb.build_session(2)
    p = next(x for x in facts if x["placement"] == "user" and x["lang"] == "en")
    q = rf.question(rf.fact(p["fact"]), "same", "ask")
    cases = tmp_path / "c.json"
    cases.write_text(json.dumps({"messages": msgs, "queries": [{"id": "q", "text": q}]}))
    subprocess.run([str(PROBE), str(cases), str(tmp_path / "o.json")], check=True)
    res = json.loads((tmp_path / "o.json").read_text())["queries"][0]
    assert any(rb.covers(s, p["at"]) for s in res["taken"])
    assert shutil.which("python3")
