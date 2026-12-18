# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import subprocess

import case_collisions


def test_clean_paths_pass():
    paths = [
        "LICENSES/MIT.txt",
        "release/licenses/go-app-LICENSES.txt",
        "app/internal/server/server.go",
        "docs/README.md",
    ]
    assert case_collisions.find_collisions(paths) == []


def test_directory_case_collision_fails():
    paths = [
        "LICENSES/MIT.txt",
        "licenses/overview.txt",
    ]
    problems = case_collisions.find_collisions(paths)
    assert problems == ["case collision: LICENSES vs licenses"]


def test_file_case_collision_fails():
    paths = [
        "docs/Guide.md",
        "docs/guide.md",
    ]
    problems = case_collisions.find_collisions(paths)
    assert problems == ["case collision: docs/Guide.md vs docs/guide.md"]


def test_file_and_directory_case_collision_fails():
    paths = [
        "tools/Foo/bar.py",
        "tools/foo",
    ]
    problems = case_collisions.find_collisions(paths)
    assert problems == ["case collision: tools/Foo vs tools/foo"]


def test_main_runs_on_git_repo(repo, capsys):
    for rel in ("LICENSES/MIT.txt", "release/licenses/overview.txt"):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    assert case_collisions.main() == 0
    assert "case-collisions: ok" in capsys.readouterr().out

    # Add a colliding tracked file in the same repo.
    bad = repo / "docs/Note.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("a\n", encoding="utf-8")
    (repo / "docs/note.md").write_text("b\n", encoding="utf-8")
    subprocess.run(["git", "add", "docs/Note.md", "docs/note.md"], cwd=repo, check=True)
    assert case_collisions.main() == 1
    assert "docs/Note.md vs docs/note.md" in capsys.readouterr().err


def test_a_tracked_symlink_fails_and_a_file_passes():
    lines = [
        "100755 3f2a1b 0\tengine/cmake/test-shims/systemctl",
        "120000 9c8d7e 0\tengine/cmake/test-shims/launchctl",
    ]
    assert case_collisions.find_symlinks(lines) == [
        "symlink: engine/cmake/test-shims/launchctl (copy the target instead)"
    ]
