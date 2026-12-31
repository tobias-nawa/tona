# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The checks the ruleset of `main` requires must be named like jobs of the workflows (a wrong name locks every PR)."""

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Posted by hand after the golden comparison (scripts/gpu-status.sh): no workflow job has this name
COMMIT_STATUSES = {"maintainer-verify"}


def required_checks() -> list[str]:
    text = (ROOT / "scripts/github-setup.sh").read_text(encoding="utf-8")
    m = re.search(r"^REQUIRED_CHECKS=\(([^)]*)\)", text, re.MULTILINE)
    assert m, "REQUIRED_CHECKS not found in scripts/github-setup.sh"
    return m.group(1).split()


def job_names(path: Path) -> list[str]:
    """Display names of the jobs of one workflow: `name:` of the job, else its id (what GitHub reports as the check)."""
    names: list[str] = []
    in_jobs = False
    job_id = ""
    named = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\S", line):
            in_jobs = line.startswith("jobs:")
            continue
        if not in_jobs:
            continue
        m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if m:
            if job_id and not named:
                names.append(job_id)
            job_id, named = m.group(1), False
            continue
        m = re.match(r"^    name:\s*(.+?)\s*$", line)
        if m and job_id and not named:
            names.append(m.group(1).strip("\"'"))
            named = True
    if job_id and not named:
        names.append(job_id)
    return names


def test_every_required_check_is_a_job_name():
    jobs = {name for wf in (ROOT / ".github/workflows").glob("*.yml") for name in job_names(wf)}
    missing = [c for c in required_checks() if c not in jobs and c not in COMMIT_STATUSES]
    assert not missing, f"required checks without a workflow job of that name: {missing}"


def test_job_name_parser():
    names = job_names(ROOT / ".github/workflows/tests.yml")
    assert names == [
        "changes",
        "engine-cpu-tests",
        "engine-sanitizers",
        "engine-openssl4",
        "clang-tidy",
        "hardening",
        "mini-tokens",
        "e2e-cpu",
        "ubuntu-no-gpu",
        "lint-tidy",
        "coverage",
        "coverage-py",
        "engine-macos",
        "engine-windows",
        "engine-windows-cuda",
        "ui-app",
        "app-windows",
        "backup-remote-integration",
        "fullstack-e2e",
        "release-build-windows",
        "engine-windows-hip",
        "tests-ok",
        "main-health",
    ]
    assert job_names(ROOT / ".github/workflows/check.yml") == [
        "changes",
        "gates",
        "commits",
        "agent-config",
        "installer",
        "dependency-review",
        "check-ok",
        "main-health",
    ]
    assert job_names(ROOT / ".github/workflows/pr-meta.yml") == ["prior-art", "pr-text", "pr-meta-ok"]
    assert job_names(ROOT / ".github/workflows/mobile.yml") == [
        "changes",
        "android-tests",
        "ios-tests",
        "mobile-ok",
        "main-health",
    ]


def test_workflows_use_github_hosted_runners_only():
    # GitHub-hosted runners only, never self-hosted (a public repository, docs/contribute/github.md)
    for wf in (ROOT / ".github/workflows").glob("*.yml"):
        for line in wf.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*runs-on:\s*(\S+)", line)
            assert not m or m.group(1).startswith(("ubuntu-", "macos-", "windows-")), f"{wf.name}: {line.strip()}"


def test_summary_jobs_need_every_other_job():
    # A job missing from `needs` of its summary job could fail without blocking a merge
    for wf in ("tests", "check", "fuzz", "pr-meta", "mobile"):
        text = (ROOT / f".github/workflows/{wf}.yml").read_text(encoding="utf-8")
        m = re.search(rf"^  {wf}-ok:.*?needs: \[([^\]]*)\]", text, re.MULTILINE | re.DOTALL)
        assert m, f"{wf}-ok not found"
        needed = {n.strip() for n in m.group(1).split(",")}
        ids = set(re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", text.split("\njobs:\n", 1)[1], re.MULTILINE))
        # main-health runs after the summary job, on a push to main only (scripts/ci-main-health.sh)
        assert needed == ids - {f"{wf}-ok", "main-health"}, f"{wf}: needs {sorted(needed)} but jobs are {sorted(ids)}"


def _release_tag_patterns() -> set[str]:
    patterns: set[str] = set()
    for wf in sorted((ROOT / ".github/workflows").glob("release*.yml")):
        text = wf.read_text(encoding="utf-8")
        for m in re.finditer(r"^\s*tags:\s*\[([^\]]+)\]", text, re.MULTILINE):
            for raw in m.group(1).split(","):
                if tag := raw.strip().strip("\"'"):
                    patterns.add(f"refs/tags/{tag}")
    return patterns


def test_release_tag_ruleset_covers_every_release_workflow_tag_pattern():
    setup = (ROOT / "scripts/github-setup.sh").read_text(encoding="utf-8")
    m = re.search(r"tags_ruleset\(\).*?include:\s*\[([^\]]+)\]", setup, re.DOTALL)
    assert m, "tags_ruleset include list not found in scripts/github-setup.sh"
    protected = {item.strip().strip("\"'") for item in m.group(1).split(",") if item.strip()}
    declared = _release_tag_patterns()
    assert {"refs/tags/v*", "refs/tags/mobile-v*"} <= declared
    assert declared <= protected, f"unprotected release tag patterns: {sorted(declared - protected)}"


def _dry_run_main_ruleset_checks(extra_env: dict[str, str] | None = None) -> list[str]:
    env = dict(os.environ)
    env.pop("REQUIRE_MAINTAINER_VERIFY", None)
    if extra_env:
        env.update(extra_env)
    out = subprocess.run(
        ["bash", str(ROOT / "scripts/github-setup.sh"), "owner/repo"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"<<'JSON'\n(\{.*?\n\})\nJSON", out.stdout, re.DOTALL)
    assert match, "main ruleset JSON not found in dry-run output"
    ruleset = json.loads(match.group(1))
    status_rule = next(r for r in ruleset["rules"] if r["type"] == "required_status_checks")
    return [c["context"] for c in status_rule["parameters"]["required_status_checks"]]


def test_github_setup_maintainer_verify_toggle():
    expected_with_mv = ["check-ok", "tests-ok", "pr-meta-ok", "mobile-ok", "maintainer-verify"]
    expected_without_mv = ["check-ok", "tests-ok", "pr-meta-ok", "mobile-ok"]
    assert _dry_run_main_ruleset_checks() == expected_with_mv
    assert _dry_run_main_ruleset_checks({"REQUIRE_MAINTAINER_VERIFY": "1"}) == expected_with_mv
    assert _dry_run_main_ruleset_checks({"REQUIRE_MAINTAINER_VERIFY": "0"}) == expected_without_mv
    env = {**os.environ, "REQUIRE_MAINTAINER_VERIFY": "2"}
    bad = subprocess.run(
        ["bash", str(ROOT / "scripts/github-setup.sh"), "owner/repo"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2


def test_mobile_workflow_has_unconditional_pr_trigger_and_main_health():
    text = (ROOT / ".github/workflows/mobile.yml").read_text(encoding="utf-8")
    pr_section = text.split("  pull_request:\n", 1)[1].split("  push:\n", 1)[0]
    assert "paths:" not in pr_section, "mobile.yml pull_request trigger must not filter paths (mobile-ok is required)"
    assert "if: always() && github.event_name == 'push' && github.ref == 'refs/heads/main'" in text
    assert "scripts/ci-main-health.sh green" in text
    assert "scripts/ci-main-health.sh red" in text
