"""Replay rig of the context module: the synthetic session, the recall probes and the idle-gap analysis."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "compaction"))

import idle_gaps  # noqa: E402
import probes  # noqa: E402
import synth_session  # noqa: E402

SAMPLE = ROOT / "engine" / "tests" / "data" / "compaction" / "synth-small.json"


def test_generator_is_deterministic_and_matches_the_committed_sample():
    a = synth_session.generate(30, 1, 1500)
    assert a == synth_session.generate(30, 1, 1500)
    assert a != synth_session.generate(30, 2, 1500)
    assert json.loads(SAMPLE.read_text(encoding="utf-8")) == json.loads(json.dumps(a, separators=(",", ":")))


def test_session_has_the_structure_the_probes_look_for():
    msgs = synth_session.generate(30, 1, 1500)
    assert msgs[0]["role"] == "user" and "ledgerd" in msgs[0]["content"]
    assert "Never" in msgs[2]["content"] or "Always" in msgs[2]["content"] or "Use Decimal" in msgs[2]["content"]
    tools = {c["name"] for m in msgs for c in m["calls"]}
    assert {"Read", "Edit", "Bash", "Grep"} <= tools
    reads = [c["args"]["file_path"] for m in msgs for c in m["calls"] if c["name"] == "Read"]
    assert len(reads) > len(set(reads))  # files are read again
    assert any("FAILED" in m["content"] for m in msgs if m["role"] == "tool")
    gaps = [g for _, g in idle_gaps.pauses(msgs, 14400)]
    assert min(gaps) < 3 < max(gaps)
    assert sum(g > 600 for g in gaps) >= 1  # a long break now and then


def test_probes_find_what_a_compaction_kept_and_lost():
    msgs = synth_session.generate(30, 1, 1500)
    end = len(msgs) - 1
    while msgs[end - 1]["role"] == "assistant":
        end -= 1
    tail = msgs[end - 40 : end]
    while tail[0]["role"] == "tool":
        tail = tail[1:]
    old = msgs[: end - len(tail)]
    edited, read = probes.call_paths(old)
    note = {
        "role": "user",
        "content": "Notes: edited " + " ".join(sorted(edited)) + " read " + " ".join(read),
        "calls": [],
    }
    kept = probes.score(old, [note, *tail], len(tail))
    lost = probes.score(old, [{"role": "user", "content": "nothing", "calls": []}, *tail], len(tail))
    assert kept["paths_edited"][1] > 0 and kept["paths_edited"][0] == kept["paths_edited"][1]
    assert lost["paths_edited"][0] == 0
    assert probes.replaced_part(msgs[:end], [note, *tail])[1] == len(tail)
