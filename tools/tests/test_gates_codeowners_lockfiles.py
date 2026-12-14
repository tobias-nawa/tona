# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for automatic dependency/lockfile ownership and agent_config parity in codeowners.py."""

from pathlib import Path

import agent_config
import codeowners
import protected_patterns
import pytest

ROOT = Path(__file__).resolve().parents[2]
REAL = (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8")
M = codeowners.MAINTAINER


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("app/uitest/requirements.txt", True),
        ("app/uitest/browser.lock.toml", True),
        ("app/uitest/setup_browser.py", True),
        ("App/UITest/Setup_Browser.py", True),
        ("scripts/screenshot-requirements.txt", True),
        ("tools/gates/requirements-tidy-macos.txt", True),
        ("tools/tests/requirements.txt", True),
        ("toolchain/rocm-10.1.lock", True),
        ("toolchain/models.toml", True),
        ("toolchain/go.toml", True),
        ("toolchain/pdfium.toml", True),
        ("sub/dev-requirements.txt", True),
        ("sub/REQUIREMENTS.TXT", True),
        ("sub/custom.lock", True),
        ("sub/custom.lock.toml", True),
        ("app/uitest/views.py", False),
        ("bench/noise.toml", False),
        ("engine/layers.toml", False),
        ("README.md", False),
        ("app/toolchain/models.toml", False),
    ],
)
def test_is_dependency_lockfile_classification(path, expected):
    assert protected_patterns.is_dependency_lockfile(path) is expected


def test_live_repo_dependency_lockfiles_are_owned_and_classified():
    tracked = codeowners.tracked(str(ROOT))
    lockfiles = codeowners.dependency_lockfiles(tracked)
    for expected in (
        "app/uitest/browser.lock.toml",
        "app/uitest/requirements.txt",
        "app/uitest/setup_browser.py",
        "scripts/screenshot-requirements.txt",
        "toolchain/go.toml",
        "toolchain/models.toml",
        "toolchain/pdfium.toml",
        "toolchain/rocm-10.1.lock",
        "tools/gates/requirements.txt",
        "tools/gates/requirements-tidy-macos.txt",
        "tools/tests/requirements.txt",
    ):
        assert expected in lockfiles
    assert codeowners.check(REAL, tracked) == []
    for path in lockfiles:
        assert agent_config.classify(path), f"{path} missing from agent_config"


def test_new_lockfile_unowned_or_overridden_is_caught():
    overridden = REAL + "/pkg/ @someone\n"
    for path in (
        "pkg/requirements.txt",
        "pkg/dev-requirements.txt",
        "pkg/deps.lock",
        "pkg/browser.lock.toml",
    ):
        problems = codeowners.check(overridden, [path])
        assert any(f"{path}: owned by @someone" in p for p in problems)


def test_lockfile_missing_from_agent_config_is_caught(monkeypatch):
    real_classify = agent_config.classify

    def fake_classify(path: str) -> str | None:
        if path == "app/uitest/browser.lock.toml":
            return None
        return real_classify(path)

    monkeypatch.setattr(agent_config, "classify", fake_classify)
    problems = codeowners.check(REAL, ["app/uitest/browser.lock.toml"])
    assert any(
        "app/uitest/browser.lock.toml: dependency lockfile is not classified by tools/gates/agent_config.py" in p
        for p in problems
    )


def test_pre_commit_codeowners_hook_matches_lockfile_samples():
    real_cfg = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert codeowners.check_pre_commit_sync(real_cfg) == []
    drifted = real_cfg.replace("|^(?i:app/uitest/setup_browser\\.py)$", "")
    probs = codeowners.check_pre_commit_sync(drifted)
    assert any("app/uitest/setup_browser.py" in p for p in probs)
