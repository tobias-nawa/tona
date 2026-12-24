# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Shared fixtures: the gate scripts are plain modules next to each other, the others have no package either."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

# The skip rule (#1645): hooks live in skip_policy.py, pytest finds them here
from skip_policy import (  # noqa: F401
    pytest_addoption,
    pytest_collectreport,
    pytest_configure,
    pytest_runtest_logreport,
    pytest_sessionfinish,
    pytest_terminal_summary,
)

ROOT = Path(__file__).resolve().parents[2]
for sub in ("tools/gates", "tools", "tools/cache_sim", "tools/papers", "scripts"):
    sys.path.insert(0, str(ROOT / sub))


# The pull request jobs of CI pass these to the gates; a test that wants one sets it itself.
PULL_REQUEST_ENV = ("PR_BASE", "PR_HEAD", "PR_BODY", "PR_TITLE", "PR_AUTHOR", "PR_AUTHOR_ASSOCIATION")


@pytest.fixture(autouse=True)
def _no_pull_request_env(monkeypatch):
    for name in PULL_REQUEST_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _gpu_free_check_off(monkeypatch):
    """What the real card holds must not decide a unit test: the check has its own tests with fake readings."""
    monkeypatch.setenv("TONA_GPU_FREE_CHECK", "0")


@pytest.fixture(autouse=True)
def _desktop_guard_off(monkeypatch):
    """The tests run on a desktop with its monitors on; the guard has its own tests with a fake /sys/class/drm."""
    monkeypatch.setenv("TONA_DESKTOP_GUARD", "off")


def load_script(relative: str):
    """Imports a script whose file name is no valid module name (isa-diff.py)."""
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """An empty git repository on branch main, as the current directory (the gates ask git for the root)."""
    git(tmp_path, "init", "-q", "-b", "main")
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        git(tmp_path, "config", key, value)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write(root: Path, name: str, text: str = "") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def commit_all(root: Path, message: str = "x") -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)


@pytest.fixture
def path_without(tmp_path: Path) -> Callable[[str], str]:
    """A PATH of links to every program of the host except one, so a test does not see that tool."""

    def build(name: str) -> str:
        links = tmp_path / f"path-without-{name}"
        links.mkdir()
        for folder in map(Path, os.environ["PATH"].split(os.pathsep)):
            for tool in folder.iterdir() if folder.is_dir() else ():
                if tool.name != name and not (links / tool.name).is_symlink():
                    (links / tool.name).symlink_to(tool)
        return str(links)

    return build
