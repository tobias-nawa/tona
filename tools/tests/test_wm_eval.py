# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for scripts/wm_eval.py."""

import argparse
import io
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

import wm_eval


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_prompts_deterministic():
    first = wm_eval.prompts(5)
    assert len(first) == 5
    assert first == wm_eval.prompts(5)
    assert len(set(first)) == 5


def test_ask_with_and_without_temperature(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append((req.full_url, json.loads(req.data.decode()), timeout))
        payload = {"choices": [{"message": {"content": "hello world"}}], "usage": {"completion_tokens": 12}}
        return _FakeResponse(json.dumps(payload).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    r1 = wm_eval.ask("http://127.0.0.1:9999", "hi", 64, 7, None)
    assert r1 == {"answer": "hello world", "tokens": 12}
    assert "temperature" not in seen[0][1]

    r2 = wm_eval.ask("http://127.0.0.1:9999", "hi", 64, 8, 0.7)
    assert r2["tokens"] == 12
    assert seen[1][1]["temperature"] == 0.7


def test_cmd_gen_fresh_and_resume(tmp_path, monkeypatch, capsys):
    out = tmp_path / "gen.jsonl"
    calls = []

    def fake_ask(url, text, max_tokens, seed, temperature):
        calls.append((url, seed, max_tokens, temperature))
        return {"answer": f"resp {seed}", "tokens": 10}

    monkeypatch.setattr(wm_eval, "ask", fake_ask)

    args = argparse.Namespace(url="http://127.0.0.1:9999", out=str(out), n=2, max_tokens=50, seed=100, temperature=None)
    wm_eval.cmd_gen(args)
    assert len(calls) == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [0, 1]

    # Resuming with n=3 skips the first two completed rows
    args.n = 3
    wm_eval.cmd_gen(args)
    assert len(calls) == 3
    assert calls[-1][1] == 102
    assert "tok/s" in capsys.readouterr().out


def test_edit_operations():
    text = " ".join(f"w{i}" for i in range(60))
    pool = ["alpha", "beta", "gamma"]
    assert wm_eval.edit(text, 0.0, random.Random(1), pool) == text

    edited = wm_eval.edit(text, 1.0, random.Random(2), pool)
    assert edited != text
    assert any(w in edited.split(" ") for w in pool)


def test_run_detect_and_summarize(monkeypatch):
    seen_cmds = []

    def fake_run(cmd, capture_output, text, check):
        seen_cmds.append(cmd)
        assert capture_output and text and check
        # Last elements are the temporary text files created by run_detect
        n_files = 2
        for path in cmd[-n_files:]:
            assert Path(path).exists()
        rows = [
            {"verdict": "likely marked by Tona", "p_value": 1e-6, "score": 0.68, "counted": 120},
            {"verdict": "too short to tell", "p_value": 0.5, "score": 0.51, "counted": 12},
        ]
        stdout = "\n".join(json.dumps(r) for r in rows) + "\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    rows = wm_eval.run_detect("tona", "m.gguf", ["first text", "second text"], 50)
    assert len(rows) == 2
    assert "--first" in seen_cmds[0] and "50" in seen_cmds[0]

    wm_eval.run_detect("tona", "m.gguf", ["first text", "second text"], 0)
    assert "--first" not in seen_cmds[1]

    summary = wm_eval.summarize(rows)
    assert "1/2 marked (50.0 %)" in summary
    assert "too short 1" in summary


def test_human_windows(tmp_path):
    doc = tmp_path / "book.txt"
    doc.write_text(" ".join(f"word{i}" for i in range(2600)))
    windows = wm_eval.human_windows([str(doc)], words=20, per_file=3)
    assert len(windows) == 3
    assert all(len(w.split(" ")) == 20 for w in windows)


def test_cmd_detect_with_edits_and_human(tmp_path, monkeypatch, capsys):
    texts_file = tmp_path / "texts.jsonl"
    texts_file.write_text(
        "\n".join(
            [
                json.dumps({"id": 0, "answer": "alpha beta gamma delta epsilon", "tokens": 20}),
                json.dumps({"id": 1, "answer": "   ", "tokens": 0}),
            ]
        )
        + "\n"
    )
    human_file = tmp_path / "human.txt"
    human_file.write_text(" ".join(f"tok{i}" for i in range(2600)))

    def fake_detect(_tona, _model, texts, _first):
        return [{"verdict": "likely marked by Tona", "p_value": 1e-4, "score": 0.65, "counted": 100} for _ in texts]

    monkeypatch.setattr(wm_eval, "run_detect", fake_detect)

    args = argparse.Namespace(
        tona="tona",
        model="m.gguf",
        texts=str(texts_file),
        first="100",
        edit="0.1",
        human=[str(human_file)],
    )
    wm_eval.cmd_detect(args)
    out = capsys.readouterr().out
    assert "first 100 tokens:" in out
    assert "first all tokens:" in out
    assert "edited 10% of the words" in out
    assert "human text, windows of 150 words:" in out
    assert "human text, windows of 400 words:" in out


def test_stats_single_and_pair(tmp_path, capsys):
    log_a = tmp_path / "a.log"
    log_b = tmp_path / "b.log"
    log_a.write_text(
        "noise line\n"
        "wm_stats mark=0 n=100 marked=0 nll=1.20 entropy=1.18\n"
        "wm_stats mark=0 n=120 marked=0 nll=1.30 entropy=1.25\n"
    )
    log_b.write_text(
        "wm_stats mark=1 n=110 marked=90 nll=1.22 entropy=1.19\n"
        "wm_stats mark=1 n=130 marked=105 nll=1.28 entropy=1.24\n"
    )

    sa = wm_eval.load_stats(str(log_a))
    assert len(sa) == 2
    d, lo, hi = wm_eval.boot_diff([1.0, 1.2], [1.5, 1.7])
    assert lo <= d <= hi

    wm_eval.cmd_stats(argparse.Namespace(a=str(log_a), b=None))
    out_single = capsys.readouterr().out
    assert "responses: 2; mean(-log p - entropy)" in out_single

    wm_eval.cmd_stats(argparse.Namespace(a=str(log_a), b=str(log_b)))
    out_pair = capsys.readouterr().out
    assert "responses: A 2, B 2; tokens: A 220, B 240" in out_pair
    assert "-log p of the drawn token (nats):" in out_pair


def test_main_dispatch(tmp_path, monkeypatch, capsys):
    log_a = tmp_path / "a.log"
    log_a.write_text("wm_stats mark=1 n=50 marked=40 nll=1.10 entropy=1.05\n")
    monkeypatch.setattr(sys, "argv", ["wm_eval.py", "stats", str(log_a)])
    assert wm_eval.main() == 0
    assert "responses: 1;" in capsys.readouterr().out
