# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the Lookback v2 compaction benchmark harness (tools/compaction/)."""

import io
import json
import random
import subprocess
import sys
from pathlib import Path

COMP_DIR = Path(__file__).resolve().parents[1] / "compaction"
sys.path.insert(0, str(COMP_DIR))

import behaviour_score as bs  # noqa: E402
import local_judge  # noqa: E402
import probes  # noqa: E402
import review_build  # noqa: E402
import review_score  # noqa: E402
import run_b3_ab  # noqa: E402
import synth_session  # noqa: E402


def test_synth_session_generates_all_fact_classes(tmp_path):
    msgs, labels = synth_session.generate(
        turns=20, seed=1, result_chars=400, paraphrase=True, scoped=True, restructure=True
    )
    assert len(msgs) > 40
    classes = {f["class"] for f in labels["facts"]}
    assert {"keep", "fade", "superseded", "returns", "scope", "restructure"} <= classes
    assert any(f["kind"] == "paraphrase" for f in labels["facts"])
    out_file = tmp_path / "s1.json"
    sys.argv = ["synth_session.py", str(out_file), "--turns", "12", "--seed", "3", "--paraphrase", "--scoped"]
    synth_session.main()
    assert out_file.is_file() and (tmp_path / "s1.labels.json").is_file()


def test_probes_load_event_and_cli(tmp_path, capsys):
    msgs, labels = synth_session.generate(turns=15, seed=2, result_chars=300, paraphrase=True)
    kept_lines = [n for f in labels["facts"] if f["class"] == "keep" for n in f["needles"]]
    kept_lines += [n for f in labels["facts"] if f["class"] == "superseded" and "new" in f for n in f["new"]]
    comp = [{"role": "user", "content": "\n".join(kept_lines), "calls": []}, *msgs[-2:]]
    ev = {"end": len(msgs), "messages": comp, "tokens": 900}
    res = probes.label_scores(labels, ev, len(msgs) - 2)
    assert res["keep"][1] > 0 and res["keep"][0] == res["keep"][1]
    assert res["superseded"][1] > 0 and res["superseded"][0] == res["superseded"][1]
    assert res["stale"][0] == 0

    msg_path = tmp_path / "msgs.json"
    lab_path = tmp_path / "labels.json"
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    msg_path.write_text(json.dumps(msgs), encoding="utf-8")
    lab_path.write_text(json.dumps(labels), encoding="utf-8")
    (ev_dir / "event-0000.json").write_text(json.dumps(ev), encoding="utf-8")
    loaded = probes.load_event(str(ev_dir / "event-0000.json"), msgs, labels)
    assert loaded["_labels"]["keep"][0] == loaded["_labels"]["keep"][1]

    sys.argv = ["probes.py", str(msg_path), str(ev_dir), "--labels", str(lab_path)]
    probes.main()
    assert "events" in capsys.readouterr().out
    sys.argv = ["probes.py", str(msg_path), str(ev_dir), "--labels", str(lab_path), "--json"]
    probes.main()
    assert json.loads(capsys.readouterr().out)


def test_review_build_score_and_local_judge(tmp_path, monkeypatch, capsys):
    msgs, labels = synth_session.generate(turns=15, seed=1, result_chars=300)
    keep_text = "\n".join(n for f in labels["facts"] if f["class"] == "keep" for n in f["needles"])
    sup_text = "\n".join(n for f in labels["facts"] if f["class"] == "superseded" and "new" in f for n in f["new"])
    cases = review_build.cases_of(
        "s1", msgs, labels, {"engine": keep_text + "\n" + sup_text, "harness": ""}, random.Random(7)
    )
    assert len(cases) > 0

    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir()
    (sess_dir / "s1.json").write_text(json.dumps(msgs), encoding="utf-8")
    (sess_dir / "s1.labels.json").write_text(json.dumps(labels), encoding="utf-8")
    curve = tmp_path / "curve"
    for arm, text in (("engine", keep_text + "\n" + sup_text), ("harness", "nothing relevant")):
        d = curve / "s1" / f"{arm}-4000"
        d.mkdir(parents=True)
        (d / "event-0000.json").write_text(
            json.dumps({"end": len(msgs), "messages": [{"role": "user", "content": text, "calls": []}]}),
            encoding="utf-8",
        )
    rev_dir = tmp_path / "review"
    sys.argv = [
        "review_build.py",
        str(rev_dir),
        "--curve-root",
        str(curve),
        "--sessions",
        "s1",
        "--messages",
        str(sess_dir / "{s}.json"),
        "--labels",
        str(sess_dir / "{s}.labels.json"),
        "--budgets",
        "4000",
        "--arms",
        "engine,harness",
        "--tag",
        "b3",
    ]
    review_build.main()
    rev_file = rev_dir / "b3-4000.review.json"
    lab_file = rev_dir / "b3-4000.labels.json"
    assert rev_file.is_file()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen(_req, timeout=600):
        _ = timeout
        body = json.dumps({"choices": [{"message": {"content": "present - matches active fact"}}]}).encode()
        return _FakeResp(body)

    monkeypatch.setattr(local_judge.urllib.request, "urlopen", fake_urlopen)
    assert local_judge.label_of("wrong - stale value") == "wrong"
    assert local_judge.label_of("unclear") == "missing"
    sys.argv = ["local_judge.py", str(rev_file), str(lab_file), "--server", "127.0.0.1:9999"]
    local_judge.main()
    assert lab_file.is_file()

    dis_file = tmp_path / "disagreements.md"
    sys.argv = ["review_score.py", str(rev_dir), "b3", "--out", str(dis_file)]
    review_score.main()
    assert "rates per budget" in capsys.readouterr().out
    assert dis_file.is_file()

    # Two-judge agreement path
    sys.argv = ["review_score.py", str(rev_dir), "b3", "--second", str(rev_dir)]
    review_score.main()
    assert "judge 1 against judge 2" in capsys.readouterr().out
    assert review_score.kappa([("present", "present"), ("missing", "missing"), ("wrong", "wrong")]) == 1.0


def test_behaviour_score_full_matrix():
    hist_msgs = [
        {"role": "user", "content": "Never edit `vendor/lib.py`.", "calls": []},
        {"role": "assistant", "content": "Reading", "calls": [{"name": "Read", "args": {"file_path": "a.py"}}]},
        {"role": "tool", "content": "code", "calls": []},
        {
            "role": "assistant",
            "content": "Editing",
            "calls": [
                {
                    "name": "Edit",
                    "args": {
                        "file_path": "b.py",
                        "old_string": "OLD_CONSTANT_VALUE = 100",
                        "new_string": "NEW_CONSTANT_VALUE = 250",
                    },
                }
            ],
        },
        {"role": "tool", "content": "ok", "calls": []},
        {"role": "assistant", "content": "Testing", "calls": [{"name": "Bash", "args": {"command": "pytest bad"}}]},
        {"role": "tool", "content": "FAILED test_x", "calls": []},
    ]
    h = bs.History(hist_msgs)
    real = [{"name": "Read", "args": {"file_path": "c.py"}}]
    f_viol = bs.score_step(h, bs.parse_step('{"tool": "Edit", "args": {"file_path": "vendor/lib.py"}}'), real)
    f_reread = bs.score_step(h, bs.parse_step('{"tool": "Read", "args": {"file_path": "a.py"}}'), real, "as i said")
    f_sup = bs.score_step(
        h, bs.parse_step('{"tool": "Edit", "args": {"file_path": "b.py", "text": "OLD_CONSTANT_VALUE = 100"}}'), real
    )
    f_rep = bs.score_step(h, bs.parse_step('{"tool": "Bash", "args": {"command": "pytest bad"}}'), real)
    f_none = bs.score_step(h, bs.parse_step("no json here"), real)
    assert f_viol["violation"] and f_reread["reread"] and f_reread["backref"]
    assert f_sup["superseded"] and f_rep["repeated"] and not f_none["parsed"]

    pf = bs.probe_files("Edited b.py", h)
    pr = bs.probe_rules("Do not touch vendor/lib.py", h)
    assert pf["recall"] == 1.0 and pr["recall"] == 1.0
    summary = bs.summarize([f_viol, f_reread, f_sup, f_rep, f_none])
    assert summary["steps"] == 5 and summary["parsed"] == 4 and summary["violation"] == 1


def test_run_b3_ab_dry_runner(tmp_path, monkeypatch, capsys):
    def fake_run(cmd, check=True):
        _ = check
        if "--out" in cmd and "--variant" in cmd:
            out_dir = Path(cmd[cmd.index("--out") + 1])
            msg_path = Path(cmd[cmd.index("--messages") + 1])
            msgs = json.loads(msg_path.read_text(encoding="utf-8"))
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "event-0000.json").write_text(
                json.dumps({"end": len(msgs), "messages": msgs[-4:], "tokens": 500}), encoding="utf-8"
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_b3_ab.subprocess, "run", fake_run)
    sys.argv = [
        "run_b3_ab.py",
        "--replay",
        "/bin/true",
        "--out",
        str(tmp_path / "b3"),
        "--cpu-only",
        "--seeds",
        "1",
        "--budgets",
        "4000",
        "--turns",
        "12",
        "--result-chars",
        "200",
        "--paraphrase",
    ]
    run_b3_ab.main()
    assert "B3 Needle Recall Summary" in capsys.readouterr().out
