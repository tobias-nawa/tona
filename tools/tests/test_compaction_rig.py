"""Replay rig of the context module: the synthetic session, the recall probes and the idle-gap analysis."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "compaction"))

import attribute_parts  # noqa: E402
import idle_gaps  # noqa: E402
import probes  # noqa: E402
import synth_session  # noqa: E402

SAMPLE = ROOT / "engine" / "testing" / "data" / "compaction" / "synth-small.json"


def test_generator_is_deterministic_and_matches_the_committed_sample():
    a, labels = synth_session.generate(30, 1, 1500)
    assert (a, labels) == synth_session.generate(30, 1, 1500)
    assert a != synth_session.generate(30, 2, 1500)[0]
    assert json.loads(SAMPLE.read_text(encoding="utf-8")) == json.loads(json.dumps(a, separators=(",", ":")))
    sidecar = json.loads(SAMPLE.with_suffix(".labels.json").read_text(encoding="utf-8"))
    assert sidecar == json.loads(json.dumps(labels))


def test_session_has_the_structure_the_probes_look_for():
    msgs, _ = synth_session.generate(30, 1, 1500)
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
    msgs, _ = synth_session.generate(30, 1, 1500)
    end = len(msgs) - 1
    while msgs[end - 1]["role"] == "assistant":
        end -= 1
    tail = msgs[end - 6 : end]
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


def test_paraphrased_reversals_share_no_identifier_and_count_apart():
    msgs, labels = synth_session.generate(40, 1, 1500, True)
    free = [f for f in labels["facts"] if f["kind"] == "paraphrase"]
    assert len(free) == 3 and all("new" in f for f in free)
    for f in free:
        old = synth_session.json.dumps(msgs[f["msg_old"]])
        new = synth_session.json.dumps(msgs[f["msg_new"]])
        assert f["old"][0] in old and f["new"][0] in new
        assert f["old"][0] not in new and "sky_" not in new
    plain = synth_session.generate(40, 1, 1500)
    assert all(f["kind"] != "paraphrase" for f in plain[1]["facts"])


def test_scoped_cases_plant_two_products_and_a_scope_correction():
    msgs, labels = synth_session.generate(40, 1, 1500, False, True)
    scope = [f for f in labels["facts"] if f["class"] == "scope"]
    assert len(scope) == 9 and sum(f["kind"] == "scope_correction" for f in scope) == 3
    for f in scope:
        assert all(n in synth_session.json.dumps(msgs[f["msg"]]) for n in f["needles"])
    assert not any(f["class"] == "superseded" and f["kind"] == "two_products" for f in labels["facts"])
    assert not any(f["class"] == "scope" for f in synth_session.generate(40, 1, 1500)[1]["facts"])


def test_labels_point_at_their_facts_and_cover_every_class():
    msgs, labels = synth_session.generate(30, 1, 1500)
    classes = {}
    for f in labels["facts"]:
        classes.setdefault(f["class"], []).append(f)
        for needle, idx in [(n, f["msg"]) for n in f.get("needles", [])] + [
            (n, f["msg_old"]) for n in f.get("old", [])
        ]:
            assert needle in synth_session.json.dumps(msgs[idx])
        for needle in f.get("new", []):
            assert needle in synth_session.json.dumps(msgs[f["msg_new"]])
    assert {"keep", "fade", "superseded", "returns"} <= set(classes)
    assert all(len(v) >= 3 for v in classes.values())
    returns = classes["returns"]
    assert all(f["return_msg"] - f["msg"] > 100 for f in returns)  # quiet for many messages
    assert [c["end"] for c in labels["checkpoints"]] == [f["return_msg"] + 1 for f in returns]
    assert all(msgs[c["end"] - 1]["role"] == "user" for c in labels["checkpoints"])


def test_label_scores_count_stale_facts_as_errors():
    msgs, labels = synth_session.generate(30, 1, 1500)
    sup = next(f for f in labels["facts"] if f["class"] == "superseded" and "new" in f)
    end = sup["msg_new"] + 5
    old_only = {"end": end, "messages": [{"role": "user", "content": sup["old"][0], "calls": []}]}
    both = {"end": end, "messages": [{"role": "user", "content": sup["old"][0] + " " + sup["new"][0], "calls": []}]}
    only_this = {"facts": [sup], "checkpoints": []}
    assert probes.label_scores(only_this, old_only, end)["stale"] == (1, 1)
    assert probes.label_scores(only_this, both, end)["stale"] == (0, 1)
    assert probes.label_scores(only_this, both, end)["superseded"] == (1, 1)
    del msgs, labels


def test_fit_recovers_the_direction_of_the_features():
    import random

    import fit_weights

    r = random.Random(3)
    rows = []
    for _ in range(300):
        x = [r.random() for _ in fit_weights.FEATURES]
        y = 1 if x[3] - x[4] + 0.1 * r.random() > 0.3 else 0  # importance up, stale down
        rows.append((x, y))
    cols = list(range(len(fit_weights.FEATURES)))
    w, _ = fit_weights.fit(rows, cols, epochs=300)
    assert w[3] > 0 > w[4]
    assert abs(w[3]) > abs(w[1]) and abs(w[4]) > abs(w[1])
    assert fit_weights.auc(rows, lambda x: w[3] * x[3] + w[4] * x[4]) > 0.9


def test_capture_history_joins_before_and_after_the_harness_compaction():
    import capture_to_messages as cap

    requests = [["s", "a"], ["s", "a", "b"], ["s", "x"], ["s", "x", "c"], ["s", "x", "c", "d"]]
    assert cap.history(requests, 2, 2) == ["s", "a", "b", "c", "d"]
    call = {"id": "1", "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'}}
    converted = cap.convert({"role": "assistant", "content": None, "tool_calls": [call]})
    assert converted["calls"][0]["args"] == {"file_path": "a.py"}


def test_score_capture_counts_needles_of_the_first_request_after_the_compaction(tmp_path):
    import score_capture

    def req(*texts):
        return {"request": {"messages": [{"role": "user", "content": t} for t in texts]}}

    lines = [req("a"), req("a", "b"), req("compact"), req("s", "n", "summary with alpha"), req("s", "n", "x", "y")]
    (tmp_path / "requests.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    facts = [
        {"id": "F1", "class": "keep", "kind": "k", "msg": 0, "needles": ["alpha"]},
        {"id": "F2", "class": "keep", "kind": "k", "msg": 1, "needles": ["beta"]},
        {"id": "F3", "class": "returns", "kind": "k", "msg": 0, "needles": ["alpha"], "return_msg": 1},
    ]
    labels = {"facts": facts, "compaction_request_index": [2]}
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    result = score_capture.score_session(tmp_path)
    assert result["keep"] == (1, 2) and result["returns"] == (1, 1)


def test_capture_clips_long_tool_results_only():
    import capture_to_messages as cap

    long = "x" * 5000
    assert len(cap.convert({"role": "tool", "content": long}, 2000)["content"]) < 2200
    assert cap.convert({"role": "tool", "content": long}, 0)["content"] == long
    assert cap.convert({"role": "user", "content": long}, 2000)["content"] == long


def test_restructure_cases_label_scopes_and_expected_operations():
    msgs, labels = synth_session.generate(40, 1, 1500, False, False, True)
    facts = [f for f in labels["facts"] if f["class"] == "restructure"]
    assert sum(f["kind"] == "late_central" for f in facts) == 3 and sum(f["kind"] == "merge" for f in facts) == 3
    entries = [f for f in facts if f["kind"] == "module_entry"]
    assert len(entries) == 12 and all("scope" in f for f in entries)
    for f in facts:
        assert all(n in synth_session.json.dumps(msgs[f["msg"]]) for n in f["needles"])
    assert not any(f["class"] == "restructure" for f in synth_session.generate(40, 1, 1500)[1]["facts"])


def test_attribute_parts_names_the_part_that_holds_a_fact(tmp_path):
    def event(directory, standing, overview):
        head = standing + "## Overview of all earlier work\n" + overview + "\n## Earlier work, oldest first\nS1\n"
        directory.mkdir()
        msgs = [{"role": "user", "content": head}, {"role": "user", "content": "tail"}]
        (directory / "event-0000.json").write_text(json.dumps({"messages": msgs}), encoding="utf-8")

    event(tmp_path / "a", "- rule one\n", "nothing")
    event(tmp_path / "b", "- rule one\n", "limit LIM_1 is 7")
    fact = {"class": "keep", "needles": ["LIM_1"]}
    assert attribute_parts.held_by(fact, attribute_parts.parts_of(str(tmp_path / "a"))) == []
    assert attribute_parts.held_by(fact, attribute_parts.parts_of(str(tmp_path / "b"))) == ["overview"]
