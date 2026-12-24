# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/cpu_backend_check.py: the verdict follows the exit code of tona-check, and the script runs it on every mini
model (a stand-in for tona-check here; the real run is the ctest `cpu_backend`)."""

import os
import stat
import sys
from pathlib import Path

import pytest
from conftest import load_script

cb = load_script("tools/cpu_backend_check.py")

posix_only = pytest.mark.skipif(os.name == "nt", reason="the stand-in is a shell script")


def stand_in(tmp_path: Path, code: int) -> str:
    path = tmp_path / "tona-check"
    path.write_text(f"#!/bin/sh\necho 'Check: ok' >&2\necho 'Widths: ok' >&2\nexit {code}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@posix_only
def test_check_is_true_for_exit_zero_and_false_otherwise(tmp_path, capsys):
    assert cb.check(stand_in(tmp_path, 0), "m.gguf", "coder")
    assert "coder: ok" in capsys.readouterr().out
    assert not cb.check(stand_in(tmp_path, 1), "m.gguf", "bolt")
    assert "bolt: FAILED" in capsys.readouterr().out


def nll_stand_in(tmp_path: Path, shift: str) -> str:
    """Writes the rows of a 60-token prompt: all of them for the long segment, all but each 20th for the short one."""
    path = tmp_path / "tona-check"
    path.write_text(
        "#!/bin/sh\ni=0\nwhile [ $i -lt 60 ]; do\n"
        '  if [ "$TONA_CHECK_NLL_ONLY" = 1000 ]; then echo "$i 1.0"\n'
        f'  elif [ $((i % 20)) -ne 19 ]; then echo "$i {shift}"; fi\n'
        '  i=$((i + 1))\ndone > "$TONA_CHECK_NLL"\n'
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@posix_only
def test_nll_only_compares_the_rows_of_two_segment_sizes(tmp_path, capsys):
    assert cb.nll_only_check(nll_stand_in(tmp_path, "1.0"), "m.gguf", "coder")
    assert "57 of 60 rows" in capsys.readouterr().out
    assert not cb.nll_only_check(nll_stand_in(tmp_path, "1.1"), "m.gguf", "coder")
    assert not cb.nll_only_check(stand_in(tmp_path, 0), "m.gguf", "coder")  # exit 0 without a file


def test_main_runs_every_mini_model_and_reports(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(cb.mini_token_check, "build_model", lambda model_id, models, **_kw: f"{models}/{model_id}.gguf")
    monkeypatch.setattr(cb, "check", lambda _exe, _model, model_id, *_: seen.append(model_id) or model_id != "bolt")
    monkeypatch.setattr(cb, "nll_only_check", lambda *_: True)
    monkeypatch.setattr(sys, "argv", ["cpu_backend_check.py", "--build", str(tmp_path), "--models", "M"])
    assert cb.main() == 1
    assert seen == list(cb.mini_token_check.MODELS)
    assert "cpu backend check: FAILED" in capsys.readouterr().out
    monkeypatch.setattr(cb, "check", lambda *_: True)
    assert cb.main() == 0
    assert "identical" in capsys.readouterr().out
    monkeypatch.setattr(cb, "nll_only_check", lambda *_: False)
    assert cb.main() == 1
    monkeypatch.setattr(cb, "nll_only_check", lambda *_: True)
    seen.clear()
    monkeypatch.setattr(cb, "check", lambda _exe, _model, *rest: seen.append(rest) or True)
    monkeypatch.setattr(
        sys, "argv", ["x", "--build", str(tmp_path), "--only", "ornith", "--steps", "4", "--prompt", "f(x)"]
    )
    assert cb.main() == 0 and seen == [("ornith", 4, "f(x)")]
    monkeypatch.setattr(sys, "argv", ["x", "--build", str(tmp_path), "--only", "nope"])
    with pytest.raises(SystemExit, match="names no mini model"):
        cb.main()
