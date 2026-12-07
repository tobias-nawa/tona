# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/pr-base.sh: the base of a pull request is the merged base tip, not the stale SHA of the event (#293)."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PR_BASE = ROOT / "scripts/pr-base.sh"
CI_CHANGES = ROOT / "scripts/ci-changes.sh"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, path: str, message: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(message)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


def stale_base_repo(repo: Path) -> dict[str, str]:
    """main: A; the pull request branches from A and changes docs; main gains B (engine code); the branch merges main.

    Returns the SHAs: `a` (the stale event base), `b` (the base tip), `head` (the branch tip) and `merge` (the test
    merge commit GitHub checks out, as a detached HEAD)."""
    git(repo, "init", "-q", "-b", "main")
    a = commit(repo, "keep", "A")
    git(repo, "checkout", "-q", "-b", "pr")
    commit(repo, "docs/note.md", "pr change")
    git(repo, "checkout", "-q", "main")
    b = commit(repo, "engine/backends/cuda/k.cu", "B")
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge main", "main")
    head = git(repo, "rev-parse", "HEAD")
    # origin/main as a remote-tracking ref, and the test merge commit of the pull request
    git(repo, "update-ref", "refs/remotes/origin/main", b)
    git(repo, "checkout", "-q", "--detach", "main")
    git(repo, "merge", "-q", "--no-ff", "-m", "test merge", head)
    return {"a": a, "b": b, "head": head, "merge": git(repo, "rev-parse", "HEAD")}


def base_of(repo: Path, event: str = "pull_request", base_ref: str = "main") -> str:
    out = subprocess.run(["bash", str(PR_BASE), event, base_ref], cwd=repo, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def areas(repo: Path, base: str, head: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    out = subprocess.run(
        ["bash", str(CI_CHANGES), "pull_request", base, head],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return dict(line.split("=", 1) for line in out.stdout.split())


def test_merge_checkout_uses_first_parent(tmp_path: Path) -> None:
    shas = stale_base_repo(tmp_path)
    assert base_of(tmp_path) == shas["b"]


def test_stale_event_base_lists_main_commits_but_the_merged_base_does_not(tmp_path: Path) -> None:
    shas = stale_base_repo(tmp_path)
    stale = git(tmp_path, "diff", "--name-only", f"{shas['a']}...HEAD").split()
    assert "engine/backends/cuda/k.cu" in stale  # the bug: main's own commit looks like a change of the pull request
    fixed = git(tmp_path, "diff", "--name-only", f"{base_of(tmp_path)}...HEAD").split()
    assert fixed == ["docs/note.md"]


def test_ci_changes_with_merged_base_sees_only_the_pull_request(tmp_path: Path) -> None:
    shas = stale_base_repo(tmp_path)
    assert areas(tmp_path, shas["a"], shas["head"])["cuda"] == "true"
    merged = areas(tmp_path, base_of(tmp_path), shas["head"])
    assert merged["cuda"] == "false"
    assert merged["cpp"] == "false"


def test_commit_range_excludes_main_commits(tmp_path: Path) -> None:
    shas = stale_base_repo(tmp_path)
    stale = git(tmp_path, "rev-list", f"{shas['a']}..{shas['head']}").split()
    fixed = git(tmp_path, "rev-list", f"{base_of(tmp_path)}..{shas['head']}").split()
    assert shas["b"] in stale
    assert shas["b"] not in fixed
    assert len(fixed) == 2  # the pull request's own commit and its merge of main


def test_head_checkout_falls_back_to_merge_base_with_origin(tmp_path: Path) -> None:
    shas = stale_base_repo(tmp_path)
    # A checkout of the head itself (no test merge): a branch up to date with main, one commit on top of it
    git(tmp_path, "checkout", "-q", "--detach", shas["b"])
    commit(tmp_path, "docs/other.md", "pr change")
    assert base_of(tmp_path) == shas["b"]


def test_push_has_no_base(tmp_path: Path) -> None:
    stale_base_repo(tmp_path)
    assert base_of(tmp_path, event="push") == ""


def test_no_merge_commit_and_no_origin_fails(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, "keep", "A")
    cmd = ["bash", str(PR_BASE), "pull_request", "main"]
    out = subprocess.run(cmd, check=False, cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 1
    assert "origin/main" in out.stderr


def test_no_workflow_diffs_against_the_event_base_sha() -> None:
    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        assert "pull_request.base.sha" not in wf.read_text(encoding="utf-8"), wf.name
