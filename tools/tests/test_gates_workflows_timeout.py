# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for job timeout-minutes enforcement in tools/gates/workflows.py."""

import sys

import pytest
import workflows
from conftest import write


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["workflows.py", *files])
    return workflows.main()


@pytest.mark.parametrize(
    "job_body",
    [
        "    runs-on: ubuntu-latest\n    steps:\n      - run: true\n",
        "    runs-on: ubuntu-latest\n    timeout-minutes: 0\n    steps:\n      - run: true\n",
        "    runs-on: ubuntu-latest\n    timeout-minutes: -5\n    steps:\n      - run: true\n",
        "    runs-on: ubuntu-latest\n    timeout-minutes: true\n    steps:\n      - run: true\n",
    ],
)
def test_job_missing_or_non_positive_timeout_is_rejected(repo, monkeypatch, capsys, job_body):
    text = f"name: t\non: push\npermissions: {{}}\njobs:\n  build:\n{job_body}"
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "timeout-minutes" in capsys.readouterr().err


def test_job_with_positive_timeout_or_reusable_uses_passes(repo, monkeypatch):
    text = (
        "name: t\non: push\npermissions: {}\njobs:\n"
        "  a:\n    runs-on: ubuntu-latest\n    timeout-minutes: 15\n    steps:\n      - run: true\n"
        "  b:\n    uses: ./.github/workflows/other.yml\n"
    )
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


def test_all_tracked_workflows_have_valid_timeouts():
    from pathlib import Path

    wf_dir = Path(__file__).resolve().parents[2] / ".github/workflows"
    for wf in sorted(wf_dir.glob("*.yml")):
        rel = f".github/workflows/{wf.name}"
        problems = workflows.check_file(rel, wf.read_text(encoding="utf-8"))
        assert problems == [], f"{rel}: {problems}"


def test_mobile_workflow_watches_all_api_domain_packages():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / ".github/workflows/mobile.yml").read_text(encoding="utf-8")
    push_block = text.split("  push:\n", 1)[1].split("\npermissions:", 1)[0]
    changes_block = text.split("  changes:\n", 1)[1].split("  android-tests:\n", 1)[0]
    for pkg in ("chats", "documents", "canvas", "sources", "modelctl"):
        assert f'"app/internal/{pkg}/**"' in push_block
        assert f"app/internal/{pkg}/*" in changes_block
