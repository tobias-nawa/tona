# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/ci-main-health.sh: one main-red issue per workflow, opened on a failed push run, closed by a passing one."""

import itertools
import json
import os
import re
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


WORKFLOWS = [("tests", "tests-ok"), ("check", "check-ok")]


def job(workflow: str, name: str) -> str:
    text = (ROOT / f".github/workflows/{workflow}.yml").read_text(encoding="utf-8")
    body = text.split(f"\n  {name}:\n", 1)[1]
    return re.split(r"\n  \S", body, maxsplit=1)[0]


def step_script(job_text: str, step: str) -> str:
    """The shell script of the step named `step`, either `run: <line>` or a `run: |` block."""
    after = job_text.split(f"- name: {step}\n", 1)[1]
    inline = re.search(r"^ +run: (.*)$", after, re.MULTILINE)
    assert inline, step
    if inline.group(1) != "|":
        return inline.group(1)
    lines = after[inline.end() + 1 :].splitlines()
    block = itertools.takewhile(lambda line: line.startswith(" " * 10) or not line, lines)
    return "\n".join(line[10:] for line in block)


def classify(tmp_path: Path, workflow: str, need: str, results: str) -> tuple[str, int]:
    """Runs the classification and gate steps of the summary job; returns the outcome and the gate's exit code."""
    text = job(workflow, need)
    assert "outcome: ${{ steps.classify.outputs.outcome }}" in text
    out = tmp_path / "github_output"
    out.write_text("")
    script = step_script(text, "Classify the needed jobs")
    env = {"PATH": os.environ["PATH"], "RESULTS": results, "GITHUB_OUTPUT": str(out)}
    subprocess.run(["bash", "-e", "-c", script], env=env, check=True, capture_output=True)
    outcome = out.read_text().strip().removeprefix("outcome=")
    gate = step_script(text, "Every needed job passed or was skipped")
    env = {"PATH": os.environ["PATH"], "OUTCOME": outcome}
    return outcome, subprocess.run(["bash", "-e", "-c", gate], env=env, check=False).returncode


@pytest.mark.parametrize(("workflow", "need"), WORKFLOWS)
@pytest.mark.parametrize(
    ("results", "outcome"),
    [
        ("success skipped success", "success"),
        ("skipped skipped", "success"),
        ("success failure skipped", "failure"),
        ("cancelled success", "cancelled"),
        ("cancelled failure", "failure"),
        ("failure cancelled", "failure"),
    ],
)
def test_the_summary_job_classifies_and_fails_on_anything_but_success(tmp_path, workflow, need, results, outcome):
    # Failure wins over cancelled; the required check stays red for both, as the ruleset expects
    got, code = classify(tmp_path, workflow, need, results)
    assert got == outcome
    assert (code == 0) == (outcome == "success")


def health_calls(tmp_path: Path, workflow: str, outcome: str) -> list[str]:
    """Runs the main-health step with a stand-in ci-main-health.sh; returns the states it was called with."""
    fake = tmp_path / "scripts/ci-main-health.sh"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/sh\necho "$1" >> "$FAKE_LOG"\n')
    fake.chmod(0o755)
    log = tmp_path / "health.log"
    log.write_text("")
    script = step_script(job(workflow, "main-health"), "Open or close the main-red issue")
    env = {"PATH": os.environ["PATH"], "OUTCOME": outcome, "FAKE_LOG": str(log)}
    subprocess.run(["bash", "-e", "-c", script], env=env, cwd=tmp_path, check=True, capture_output=True)
    return log.read_text().split()


@pytest.mark.parametrize("workflow", [w for w, _ in WORKFLOWS])
@pytest.mark.parametrize(
    ("outcome", "states"), [("success", ["green"]), ("failure", ["red"]), ("cancelled", []), ("", [])]
)
def test_main_health_ignores_a_cancelled_run(tmp_path, workflow, outcome, states):
    # A newer push cancels the older run through the concurrency group; that says nothing about main (#932)
    assert health_calls(tmp_path, workflow, outcome) == states


@pytest.mark.parametrize(("workflow", "need"), WORKFLOWS)
def test_the_workflows_call_it_on_push_only(workflow, need):
    text = job(workflow, "main-health")
    assert "if: always() && github.event_name == 'push'" in text
    assert f"needs: [{need}]" in text
    assert f"OUTCOME: ${{{{ needs.{need}.outputs.outcome }}}}" in text
    assert "issues: write" in text
