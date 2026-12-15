# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/gpu-status.sh: a status is only posted for a commit the build was made from."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not shutil.which("flock"), reason="flock")

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}  # fmt: skip


def git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True, env={**os.environ, **GIT_ENV}
    )
    return res.stdout.strip()


@pytest.fixture
def setup(tmp_path):
    """A repo holding the script, two commits, a build checkout at the first commit, and stubs."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "tools").mkdir()
    for name in ("gpu-status.sh", "gpu-lock.sh", "gpu_queue.py", "desktop_guard.py"):
        shutil.copy(ROOT / "scripts" / name, repo / "scripts" / name)
    plan = {"class": "C5", "goldens": ["gpu"], "profiles": ["*"], "skipped_count": 0, "needs": []}
    (repo / "tools/select_checks.py").write_text(
        f"import json, sys\nprint(json.dumps({plan!r}) if '--json' in sys.argv else 'plan')\n"
    )
    git(repo, "init", "-q", "-b", "main")
    (repo / "f.txt").write_text("a\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a")
    commit_a = git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("b\n")
    git(repo, "commit", "-q", "-am", "b")
    commit_b = git(repo, "rev-parse", "HEAD")
    checkout = tmp_path / "build-src"
    git(repo, "worktree", "add", "-q", "--detach", str(checkout), commit_a)
    build = tmp_path / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={checkout}\n")
    record = tmp_path / "gh.log"
    gh = tmp_path / "gh.sh"
    gh.write_text(f'#!/usr/bin/env bash\necho "$@" >> "{record}"\n')
    gh.chmod(0o755)
    ok = tmp_path / "ok.sh"
    ok.write_text("#!/usr/bin/env bash\nexit 0\n")
    ok.chmod(0o755)
    env = {
        **os.environ,
        "TONA_GPU_LOCK": str(tmp_path / "gpu.lock"),
        "TONA_GPU_FREE_CHECK": "0",
        "TONA_DESKTOP_GUARD": "off",
        "GPU_STATUS_GH": str(gh), "GPU_STATUS_GOLDEN": str(ok), "GPU_STATUS_GOLDEN_SERVER": str(ok), **GIT_ENV,
    }  # fmt: skip

    def run(head: str):
        cmd = [
            str(repo / "scripts/gpu-status.sh"),
            "--post",
            "--own",
            "--base",
            "main",
            "--build",
            str(build),
            "--head",
            head,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)

    return run, record, checkout, commit_a, commit_b


def test_posts_when_the_build_is_the_head(setup):
    run, record, _, commit_a, _ = setup
    res = run(commit_a)
    assert res.returncode == 0, res.stderr
    assert f"statuses/{commit_a}" in record.read_text()


def test_refuses_a_head_the_build_was_not_made_from(setup):
    run, record, _, _, commit_b = setup
    res = run(commit_b)
    assert res.returncode == 2
    assert "was built from" in res.stderr
    assert not record.exists()


def test_refuses_a_build_checkout_with_tracked_changes(setup):
    run, record, checkout, commit_a, _ = setup
    (checkout / "f.txt").write_text("dirty\n")
    res = run(commit_a)
    assert res.returncode == 2
    assert "uncommitted changes" in res.stderr
    assert not record.exists()


def test_refuses_a_build_without_cmake_cache(setup, tmp_path):
    run, record, _, commit_a, _ = setup
    (tmp_path / "build/CMakeCache.txt").unlink()
    res = run(commit_a)
    assert res.returncode == 2
    assert not record.exists()


def test_refuses_when_the_build_sources_are_gone(setup, tmp_path):
    run, record, _, commit_a, _ = setup
    (tmp_path / "build/CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/nonexistent/src\n")
    res = run(commit_a)
    assert res.returncode == 2
    assert not record.exists()
