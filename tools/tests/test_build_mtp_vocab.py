# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/build-mtp-vocab.py using temporary corpora and mocked tokenizer."""

from __future__ import annotations

import subprocess
import sys

from conftest import load_script

bmv = load_script("scripts/build-mtp-vocab.py")


def test_corpus_files_skips_ignored_and_hidden_dirs(tmp_path):
    (tmp_path / "good.py").write_text("print(1)\n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "skip.py").write_text("x = 1\n")
    (tmp_path / ".cargo").mkdir()
    (tmp_path / ".cargo" / "keep.py").write_text("y = 2\n")
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "skip2.py").write_text("z = 3\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "note.txt").write_text("ignored ext\n")

    found = bmv._corpus_files([str(tmp_path), str(tmp_path / "nonexistent")], (".py",))
    names = {p.split("/")[-1] for p in found}
    assert names == {"good.py", "keep.py"}


def test_read_small_text_and_corpus_dedup_and_cap(tmp_path, monkeypatch):
    ok1 = tmp_path / "a.py"
    ok2 = tmp_path / "b.py"
    ok3 = tmp_path / "c.py"
    bad_utf = tmp_path / "bin.py"
    big = tmp_path / "big.py"

    ok1.write_text("hello world\n")
    ok2.write_text("hello world\n")  # duplicate content -> skipped
    ok3.write_text("second unique file\n")
    bad_utf.write_bytes(b"\xff\xfe\xfd")
    big.write_bytes(b"a" * ((512 << 10) + 10))

    assert bmv._read_small_text(str(big)) is None
    assert bmv._read_small_text(str(bad_utf)) is None
    assert bmv._read_small_text(str(tmp_path / "missing.py")) is None

    monkeypatch.setattr(bmv, "CAP", 20)
    buf, total = bmv._read_corpus([str(bad_utf), str(ok1), str(ok2), str(ok3)])
    assert buf == ["hello world\n", "second unique file\n"]
    assert total >= 20


def test_count_rank_and_main_fresh_and_reuse(tmp_path, monkeypatch, capsys):
    src_py = tmp_path / "src_py"
    src_rs = tmp_path / "src_rs"
    src_py.mkdir()
    src_rs.mkdir()
    (src_py / "a.py").write_text("def f(): return 1\n")
    (src_rs / "a.rs").write_text("fn f() -> i32 { 1 }\n")

    work_dir = tmp_path / "work_vocab"
    data_dir = tmp_path / "engine" / "models" / "qwen4exp" / "data"
    data_dir.mkdir(parents=True)

    monkeypatch.setattr(bmv, "ROOT", str(tmp_path))
    monkeypatch.setattr(bmv, "WORK", str(work_dir))
    monkeypatch.setattr(bmv, "VOCAB", 500)
    monkeypatch.setattr(bmv, "N_LIST", 405)
    monkeypatch.setattr(bmv, "N_DYN", 402)
    monkeypatch.setattr(bmv, "LANGS", {"py": ([str(src_py)], (".py",)), "rs": ([str(src_rs)], (".rs",))})

    calls = []

    def fake_run(cmd, **_kw):
        calls.append(cmd)
        out = "10 10 10 20 30\n" if "corpus-py" in cmd[2] else "20 20 40 50\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out)

    monkeypatch.setattr(bmv.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["build-mtp-vocab.py"])
    bmv.main()
    assert len(calls) == 2

    vocab_inc = (data_dir / "mtp_vocab.inc").read_text()
    dyn_inc = (data_dir / "mtp_vocab_dyn.inc").read_text()
    assert "405 token IDs" in vocab_inc and "402 token IDs" in dyn_inc
    # Token 20 appears heavily in both languages, so it must rank into the small dynamic list
    assert "20," in dyn_inc
    assert "mtp_vocab.inc" in capsys.readouterr().err

    # --reuse skips re-tokenizing existing counts files
    monkeypatch.setattr(sys, "argv", ["build-mtp-vocab.py", "--reuse"])
    bmv.main()
    assert len(calls) == 2
