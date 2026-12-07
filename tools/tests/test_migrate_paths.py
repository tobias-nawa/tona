# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/migrate_paths.py on a small repository: moves, include rewrite, idempotence, two-commit flow, check mode."""

import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import migrate_paths  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "migrate_paths.py"
REAL_LAYOUT = Path(__file__).resolve().parents[1] / "migrate" / "layout.toml"

LAYOUT = """
include_roots = ["engine"]
new_roots = ["core", "base", "backends", "server"]
old_roots = ["backend", "gpu"]
skip = ["research/", "layout.toml"]
instruction_files = ["AGENTS.md"]
[cmake_vars]
PROJECT_SOURCE_DIR = "engine"

[[dir]]
from = 'engine/gpu/'
to = 'engine/backends/hip/'

[[rule]]
cuda = true
from = 'engine/backend/cuda/q4_(.*)'
to = 'engine/backends/cuda/models/qwen4exp/\\1'

[[rule]]
from = 'engine/backend/env\\.h'
to = 'engine/base/env.h'

[[rule]]
kind = "prefix"
from = 'engine/gpu/'
to = 'engine/backends/hip/'

[[rule]]
fallback = true
kind = "prefix"
from = 'engine/backend/'
to = 'engine/core/'
"""

FILES = {
    "engine/backend/env.h": "#pragma once\n",
    "engine/backend/backend.h": '#pragma once\n#include "backend/env.h"\n#include "env.h"\n',
    "engine/gpu/mega.h": '#pragma once\n#include "backend/backend.h"\n#include "mega_util.h"\n',
    "engine/gpu/mega_util.h": '#include "third.h"\n',
    "engine/server/api.cpp": '#include "backend/backend.h"\n#include "server/api.h"\n#include <vector>\n',
    "engine/server/api.h": "",
    "engine/CMakeLists.txt": (
        "add_library(x gpu/mega.h ${CMAKE_CURRENT_SOURCE_DIR}/backend/env.h server/api.cpp)\n"
        "target_include_directories(x PUBLIC ${PROJECT_SOURCE_DIR}/gpu)\n"
    ),
    "docs/a.md": "[mega](../engine/gpu/mega.h#top) and `engine/backend/env.h` and engine/gpu/ and engine/gpu/*.h\n",
    "scripts/run.sh": "cat engine/gpu/mega.h\n",
    "research/note.md": "engine/gpu/mega.h stays as written\n",
}


class Result:
    def __init__(self, returncode, stdout, stderr):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def run(repo, *args, layout="layout.toml"):
    """The script runs in this process (in `repo`), so that the coverage of its lines is measured."""
    out, err = io.StringIO(), io.StringIO()
    here = os.getcwd()
    os.chdir(repo)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = migrate_paths.main(["--layout", str(repo / layout), *args])
            except SystemExit as e:  # argparse errors
                code = e.code if isinstance(e.code, int) else 2
    finally:
        os.chdir(here)
    return Result(code, out.getvalue(), err.getvalue())


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "a@b.c")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "layout.toml").write_text(LAYOUT)
    for name, text in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def read(repo, name):
    return (repo / name).read_text()


def test_move_and_rewrite(repo):
    result = run(repo)
    assert result.returncode == 0, result.stderr
    assert not (repo / "engine/gpu/mega.h").exists()
    assert read(repo, "engine/backends/hip/mega.h") == (
        '#pragma once\n#include "core/backend.h"\n#include "mega_util.h"\n'
    )
    assert read(repo, "engine/core/backend.h") == '#pragma once\n#include "base/env.h"\n#include "base/env.h"\n'
    assert read(repo, "engine/server/api.cpp").startswith('#include "core/backend.h"\n#include "server/api.h"\n')
    assert "backends/hip/mega.h" in read(repo, "scripts/run.sh")


def test_cmake_markdown_and_plain_paths(repo):
    run(repo)
    cmake = read(repo, "engine/CMakeLists.txt")
    assert "backends/hip/mega.h" in cmake
    assert "${CMAKE_CURRENT_SOURCE_DIR}/core/backend.h" not in cmake  # env.h went to base/
    assert "${CMAKE_CURRENT_SOURCE_DIR}/base/env.h" in cmake
    assert "${PROJECT_SOURCE_DIR}/backends/hip" in cmake
    md = read(repo, "docs/a.md")
    assert "(../engine/backends/hip/mega.h#top)" in md
    assert "`engine/base/env.h`" in md
    assert "engine/backends/hip/ and engine/backends/hip/*.h" in md


def test_research_is_not_rewritten(repo):
    run(repo)
    assert read(repo, "research/note.md") == FILES["research/note.md"]


def test_second_run_changes_nothing(repo):
    run(repo)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "migrated")
    before = git(repo, "rev-parse", "HEAD")
    result = run(repo)
    assert "rewrote 0 files" in result.stdout and "moved 0 files" in result.stdout
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "rev-parse", "HEAD") == before


def test_check_fails_before_and_passes_after(repo):
    assert run(repo, "--check").returncode == 1
    run(repo)
    result = run(repo, "--check")
    assert result.returncode == 0, result.stdout


def test_dry_run_touches_nothing(repo):
    result = run(repo, "--dry-run")
    assert "moved 4 files" in result.stdout
    assert git(repo, "status", "--porcelain") == ""


def test_two_commit_flow(repo):
    run(repo, "--moves-only")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "moves")
    assert read(repo, "engine/backends/hip/mega.h").count('"backend/backend.h"') == 1
    result = run(repo, "--rewrite-only", "--from-rev", "HEAD~1")
    assert result.returncode == 0, result.stderr
    assert '#include "core/backend.h"' in read(repo, "engine/backends/hip/mega.h")
    assert '#include "mega_util.h"' in read(repo, "engine/backends/hip/mega.h")
    assert run(repo, "--check").returncode == 0


def test_branch_file_in_old_directory_is_moved(repo):
    (repo / "engine/gpu").mkdir(exist_ok=True)
    (repo / "engine/gpu/new_op.h").write_text('#include "backend/env.h"\n#include "mega_util.h"\n')
    run(repo)
    assert read(repo, "engine/backends/hip/new_op.h") == '#include "base/env.h"\n#include "mega_util.h"\n'


def test_unmapped_directory_and_fallback_are_reported(repo):
    (repo / "engine/vision").mkdir()
    (repo / "engine/vision/a.h").write_text("")
    out = run(repo).stdout
    assert "unmapped files" in out and "engine/vision/a.h" in out
    assert "fallback" in out and "engine/backend/backend.h" in out


def test_cuda_split_only_with_flag(repo):
    (repo / "engine/backend/cuda").mkdir()
    (repo / "engine/backend/cuda/q4_plan.h").write_text('#include "backend/env.h"\n')
    run(repo, "--cuda-split")
    new = repo / "engine/backends/cuda/models/qwen4exp/plan.h"
    assert new.read_text() == '#include "base/env.h"\n'


def test_non_idempotent_mapping_is_refused(repo):
    (repo / "layout.toml").write_text(LAYOUT + "\n[[rule]]\nfrom = 'engine/core/(.*)'\nto = 'engine/core/x/\\1'\n")
    result = run(repo)
    assert result.returncode == 2 and "not idempotent" in result.stderr


def test_binary_and_unknown_includes_are_left_alone(repo):
    (repo / "engine/gpu/blob.bin").write_bytes(b"\xff\xfe\x00engine/gpu/")
    (repo / "engine/gpu/gen.cpp").write_text('#include "generated_table.h"\n')
    result = run(repo)
    assert result.returncode == 0
    assert (repo / "engine/backends/hip/blob.bin").read_bytes() == b"\xff\xfe\x00engine/gpu/"
    assert "generated_table.h" in result.stdout


def test_real_layout_is_idempotent_and_collision_free():
    sys.path.insert(0, str(SCRIPT.parent.parent))
    from tools.migrate import rules

    layout = rules.load(REAL_LAYOUT)
    files = [p for p in git(SCRIPT.parent.parent, "ls-files").splitlines() if p.startswith("engine/")]
    assert rules.fixed_point_errors(layout, files) == []
    assert rules.collisions(layout, files) == []
    assert [f for f in files if layout.unmapped(f)] == []


def test_instruction_files_are_listed_not_edited(repo):
    (repo / "AGENTS.md").write_text("see engine/gpu/mega.h\n")
    git(repo, "add", "-A")
    out = run(repo).stdout
    assert read(repo, "AGENTS.md") == "see engine/gpu/mega.h\n"
    assert "instruction files with old paths" in out and "AGENTS.md" in out


def test_program_names_are_renamed_as_whole_words():
    sys.path.insert(0, str(SCRIPT.parent.parent))
    from tools.migrate import rules

    layout = rules.load(REAL_LAYOUT)
    text = "run tona-gpu-gen, then tona-gpu-gen-old and build/tona-bolt-bench --x; tona-gpu-generic\n"
    assert layout.rename_programs(text) == (
        "run tona-hip-gen, then tona-gpu-gen-old and build/tona-hip-bench --x; tona-gpu-generic\n"
    )
    assert layout.rename_programs(layout.rename_programs(text)) == layout.rename_programs(text)


def test_directory_follows_its_files_when_they_moved_together():
    sys.path.insert(0, str(SCRIPT.parent.parent))
    from tools.migrate import rules
    from tools.migrate.rewrite import Context

    layout = rules.load(REAL_LAYOUT)
    known = {"engine/tests/data/update/a.minisig", "engine/tests/data/update/b.json", "engine/tests/test_gguf.cpp"}
    ctx = Context(layout, known)
    assert ctx.dir_target("engine/tests/data/update/") == "engine/update/tests/data/"
    assert ctx.dir_target("engine/tests/data/update") == "engine/update/tests/data"
    assert ctx.dir_target("engine/tests/") == "engine/testing/"  # files in several places: the [[dir]] table
