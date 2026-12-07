# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import dir_size
from conftest import write


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["dir_size.py", *files])
    return dir_size.main()


def fill(repo, directory, n):
    for i in range(n):
        write(repo, f"{directory}/f{i}.cpp", "int x;\n")


def test_sixty_files_pass(repo, monkeypatch):
    fill(repo, "engine/server", 60)
    assert run(monkeypatch) == 0


def test_sixty_one_files_fail(repo, monkeypatch, capsys):
    fill(repo, "engine/server", 61)
    assert run(monkeypatch) == 1
    assert "engine/server/: 61 files > 60" in capsys.readouterr().err


def test_subdirectories_do_not_count(repo, monkeypatch):
    fill(repo, "engine/server", 40)
    fill(repo, "engine/server/tests", 40)
    assert run(monkeypatch) == 0


def test_with_files_only_their_directories_are_checked(repo, monkeypatch):
    fill(repo, "engine/server", 61)
    write(repo, "engine/base/env.h", "")
    assert run(monkeypatch, "engine/base/env.h") == 0
    assert run(monkeypatch, "engine/server/f0.cpp") == 1


def test_outside_engine_and_installer_and_vendored_code_are_free(repo, monkeypatch):
    fill(repo, "tools/tests", 70)
    fill(repo, "engine/third_party/x", 70)
    assert run(monkeypatch) == 0
