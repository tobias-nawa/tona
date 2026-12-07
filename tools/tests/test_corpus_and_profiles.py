# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/agent_corpus.py, tools/expert_stats.py, and scripts/make_expert_profile.py."""

from __future__ import annotations

import array
import json
import subprocess
import sys

import agent_corpus as ac
import expert_stats as es
import make_expert_profile as mep
import pytest


def test_agent_corpus_helpers_and_main(tmp_path, monkeypatch, capsys):
    assert ac.blocks("hi") == [{"type": "text", "text": "hi"}]
    assert ac.blocks(None) == []
    assert ac.result_text("raw") == "raw"
    assert ac.result_text([{"type": "text", "text": "a"}, {"type": "img"}, {"type": "text", "text": "b"}]) == "a\nb"

    proj = tmp_path / "proj1"
    proj.mkdir()
    lines = [
        "not json\n",
        json.dumps({"type": "system", "message": {"content": "skip"}}) + "\n",
        json.dumps({"type": "user", "timestamp": "2026-11-01T10:00:00Z", "message": {"content": "hello"}}) + "\n",
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": "checking"},
                        {"type": "tool_use", "name": "read", "input": {"p": "a"}},
                    ]
                },
            }
        )
        + "\n",
        json.dumps(
            {
                "type": "user",
                "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": "ok"}]}]},
            }
        )
        + "\n",
    ]
    (proj / "sess.jsonl").write_text("".join(lines), encoding="utf-8")
    # Session with no assistant output is skipped by main()
    (proj / "only_user.jsonl").write_text(
        json.dumps({"type": "user", "message": {"content": "alone"}}) + "\n", encoding="utf-8"
    )

    out_path = tmp_path / "corpus.txt"
    monkeypatch.setattr(
        sys, "argv", ["agent_corpus.py", "--root", str(tmp_path), "--min-kb", "0", "--out", str(out_path)]
    )
    assert ac.main() == 0
    raw = out_path.read_bytes().decode("utf-8")
    assert "C 2026-11-01T10:00:00Z proj1/sess" in raw
    assert "<tool_call>" in raw and "<tool_response>" in raw
    assert "1 sessions" in capsys.readouterr().out


def test_expert_stats_main_and_cache(tmp_path, monkeypatch, capsys):
    # 5 tokens, 2 layers, 3 active experts of 16
    vals = []
    for t in range(5):
        for ly in range(2):
            vals.extend([0, (t + ly) % 6 + 1, (t + ly) % 6 + 7])
    tr_path = tmp_path / "trace.bin"
    tr_path.write_bytes(array.array("h", vals).tobytes())

    monkeypatch.setattr(
        sys,
        "argv",
        ["expert_stats.py", str(tr_path), "--layers", "2", "--used", "3", "--experts", "16", "--cache-frac", "0.25"],
    )
    assert es.main() == 0
    out = capsys.readouterr().out
    assert "5 tokens, 2 layers, 3 active of 16" in out
    assert "b= 4:" in out and "b= 6:" not in out
    assert "ideal static" in out and "LRU (cold start)" in out


def test_make_expert_profile_slice_count_and_main(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mep, "ROOT", tmp_path)
    monkeypatch.setattr(mep, "MIN_OFFSET", 10)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    code = tmp_path / "work/corpus/code.txt"
    prose = tmp_path / "work/corpus/prose.txt"
    code.parent.mkdir(parents=True)
    code.write_text("x" * 200, encoding="utf-8")
    prose.write_text("y" * 200, encoding="utf-8")
    model = tmp_path / "work/models/demo-model/m.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    build = tmp_path / "work/build/b1"
    build.mkdir(parents=True)

    # Offset below MIN_OFFSET fails
    monkeypatch.setattr(
        sys, "argv", ["make_expert_profile.py", "--model", str(model), "--build", str(build), "--offset", "5"]
    )
    with pytest.raises(SystemExit, match="inside the prompts"):
        mep.main()

    # Too little text after offset fails
    short = tmp_path / "short.txt"
    short.write_text("short", encoding="utf-8")
    with pytest.raises(SystemExit, match="too little text"):
        mep.slice_ids(build, model, short, 10, 5, tmp_path)

    # Too few tokens from tokenizer fails
    def fake_short_tok(cmd, check=True, env=None, stdout=None):
        stdout.write("1 2\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mep.subprocess, "run", fake_short_tok)
    with pytest.raises(SystemExit, match="need 10"):
        mep.slice_ids(build, model, code, 10, 10, tmp_path)

    # Full main() run with mocked subprocess.run
    seen_cmds = []

    def fake_subproc(cmd, check=True, env=None, stdout=None):
        seen_cmds.append((cmd, env))
        if stdout is not None:
            stdout.write(" ".join(str(i) for i in range(12)) + "\n")
        else:
            out_file = env["TONA_EXPERT_PROFILE_OUT"]
            with open(out_file, "ab") as f:
                f.write(b"prof")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mep.subprocess, "run", fake_subproc)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_expert_profile.py",
            "--model",
            "work/models/demo-model/m.gguf",
            "--build",
            "work/build/b1",
            "--offset",
            "10",
            "--tokens",
            "8",
            "--gen",
            "4",
        ],
    )
    assert mep.main() == 0
    out_bin = tmp_path / "toolchain/profiles/demo-model.bin"
    assert out_bin.exists() and out_bin.read_bytes() == b"profprof"
    # Second bench call receives TONA_EXPERT_PROFILE to accumulate counts
    bench_envs = [env for _, env in seen_cmds if env is not None]
    assert (
        len(bench_envs) == 2 and "TONA_EXPERT_PROFILE" not in bench_envs[0] and "TONA_EXPERT_PROFILE" in bench_envs[1]
    )
    assert "8 prompt + 4 decode tokens" in capsys.readouterr().out
