# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/ci-main-health.sh: one main-red issue per workflow, opened on a failed push run, closed by a passing one."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci-main-health.sh"

# A stand-in for gh: logs every call as one JSON line and answers `issue list` with the issues in $FAKE_OPEN
FAKE_GH = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["issue", "list"]:
    jq = sys.argv[sys.argv.index("--jq") + 1]
    title = jq.split('select(.title == "', 1)[1].split('")', 1)[0]
    for issue in json.loads(os.environ.get("FAKE_OPEN", "[]")):
        if issue["title"] == title:
            print(issue["number"])
"""


def run(tmp_path: Path, state: str, open_issues: list[dict] | None = None) -> list[list[str]]:
    gh = tmp_path / "bin/gh"
    gh.parent.mkdir(exist_ok=True)
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    log.write_text("")
    env = {
        "PATH": f"{gh.parent}:{os.environ['PATH']}",
        "FAKE_LOG": str(log),
        "FAKE_OPEN": json.dumps(open_issues or []),
        "REPO": "o/r",
        "WORKFLOW": "tests",
        "SHA": "abc123",
        "RUN_URL": "https://example.invalid/run/1",
    }
    subprocess.run(["bash", str(SCRIPT), state], env=env, check=True, capture_output=True, text=True)
    return [json.loads(line) for line in log.read_text().splitlines()]


def verbs(calls: list[list[str]]) -> list[str]:
    return [" ".join(c[:2]) for c in calls]


def test_red_without_an_open_issue_opens_one(tmp_path):
    calls = run(tmp_path, "red")
    assert verbs(calls) == ["issue list", "label create", "issue create"]
    create = calls[2]
    assert create[create.index("--title") + 1] == "main is red: tests"
    assert "abc123" in create[create.index("--body") + 1]


def test_red_with_an_open_issue_comments_on_it(tmp_path):
    calls = run(tmp_path, "red", [{"number": 7, "title": "main is red: tests"}])
    assert verbs(calls) == ["issue list", "issue comment"]
    assert calls[1][2] == "7"


def test_the_issue_of_another_workflow_is_not_touched(tmp_path):
    calls = run(tmp_path, "red", [{"number": 7, "title": "main is red: check"}])
    assert verbs(calls) == ["issue list", "label create", "issue create"]


def test_green_closes_the_open_issue(tmp_path):
    calls = run(tmp_path, "green", [{"number": 7, "title": "main is red: tests"}])
    assert verbs(calls) == ["issue list", "issue close"]
    assert calls[1][2] == "7"


def test_green_without_an_open_issue_does_nothing(tmp_path):
    assert verbs(run(tmp_path, "green")) == ["issue list"]


@pytest.mark.parametrize("args", [[], ["blue"], ["red", "green"]])
def test_usage_error(args):
    assert subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, check=False).returncode == 2


@pytest.mark.parametrize(("workflow", "need"), [("tests", "tests-ok"), ("check", "check-ok")])
def test_the_workflows_call_it_on_push_only(workflow, need):
    text = (ROOT / f".github/workflows/{workflow}.yml").read_text(encoding="utf-8")
    job = text.split("\n  main-health:\n", 1)[1]
    assert "if: always() && github.event_name == 'push'" in job
    assert f"needs: [{need}]" in job
    assert f"RESULT: ${{{{ needs.{need}.result }}}}" in job
    assert "issues: write" in job
