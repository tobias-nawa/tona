#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Summarize per-profile hw/<profile> commit statuses and run the release tier-1 hardware gate.

Usage:
  hw_status_report.py --sha SHA [--repo OWNER/REPO | --statuses-json FILE]
                      [--profile all|<profile>] [--pr-files FILE]
                      [--summary FILE] [--github-output FILE]
                      [--require-tier1] [--prerelease] [--skip-gate]
                      [--benchmarks FILE]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_rules


def _iter_status_entries(raw: object) -> list[dict[str, object]]:
    """Flatten single-page arrays, combined /status dicts, and gh api --slurp pages."""
    items = raw.get("statuses", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    entries: list[dict[str, object]] = []
    for item in items:
        if isinstance(item, list):
            entries.extend(sub for sub in item if isinstance(sub, dict))
        elif isinstance(item, dict):
            entries.append(item)
    return entries


def parse_statuses(raw: object) -> dict[str, dict[str, str]]:
    """Return latest {context: {state, description}} from GitHub /statuses or /status JSON."""
    latest: dict[str, dict[str, str]] = {}
    for entry in _iter_status_entries(raw):
        context = str(entry.get("context", "")).strip()
        if not context or context in latest:
            continue
        latest[context] = {
            "state": str(entry.get("state", "unknown")),
            "description": str(entry.get("description") or ""),
        }
    return latest


def fetch_statuses(repo: str, sha: str) -> dict[str, dict[str, str]]:
    """Read commit statuses for SHA through gh api (read-only)."""
    done = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", f"repos/{repo}/commits/{sha}/statuses?per_page=100"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"gh api failed ({done.returncode}): {done.stderr.strip()}")
    return parse_statuses(json.loads(done.stdout or "[]"))


def select_target_profiles(profile: str, pr_files: list[str] | None) -> tuple[list[str], str | None]:
    """Return (profiles, counter_candidate) for a PR file list or explicit profile selector."""
    if pr_files is not None:
        plan = select_rules.profile_plan(pr_files)
        return (plan.profiles, plan.counter_candidate)
    if profile == "all":
        return (list(select_rules.TIER1_PROFILES), None)
    if profile in select_rules.ALL_PROFILES:
        return ([profile], None)
    valid = ", ".join(("all", *select_rules.ALL_PROFILES))
    raise ValueError(f"unknown profile '{profile}' (expected one of: {valid})")


def _status_row(profile: str, statuses: dict[str, dict[str, str]]) -> tuple[str, str]:
    context = f"hw/{profile}"
    entry = statuses.get(context)
    if not entry:
        return ("not reported", "-")
    return (entry["state"], entry["description"] or "-")


def render_summary(
    sha: str,
    profiles: list[str],
    statuses: dict[str, dict[str, str]],
    counter: str | None,
    heading: str,
) -> str:
    """Format a Markdown status summary table for $GITHUB_STEP_SUMMARY or stdout."""
    short = sha[:12]
    lines = [f"## {heading} (`{short}`)", ""]
    if not profiles:
        lines.append("No hardware profiles are affected by this change (hosted checks only).")
        return "\n".join(lines) + "\n"
    lines += [
        "| Profile | Status context | State | Description |",
        "|---|---|---|---|",
    ]
    missing: list[str] = []
    for prof in profiles:
        state, desc = _status_row(prof, statuses)
        safe_desc = desc.replace("|", "/").replace("\n", " ")
        lines.append(f"| `{prof}` | `hw/{prof}` | `{state}` | {safe_desc} |")
        if state != "success":
            missing.append(prof)
    legacy = statuses.get("maintainer-verify")
    if legacy:
        safe_desc = (legacy["description"] or "-").replace("|", "/").replace("\n", " ")
        lines.append(f"| (legacy) | `maintainer-verify` | `{legacy['state']}` | {safe_desc} |")
    if counter:
        lines += ["", f"Counter-candidate profile (shared code changed): `{counter}`."]
    if missing:
        lines += ["", "Commands to record missing or non-passing hardware statuses:"]
        lines.append("")
        lines.append("```sh")
        for prof in missing:
            lines.append(f"scripts/gpu-status.sh --profile {prof} --head {sha} --post")
        lines.append("```")
    return "\n".join(lines) + "\n"


def evaluate_tier1_gate(statuses: dict[str, dict[str, str]], benchmarks_path: Path | None) -> list[str]:
    """Return missing or failing tier-1 release requirements."""
    problems: list[str] = []
    for prof in select_rules.TIER1_PROFILES:
        state, _ = _status_row(prof, statuses)
        if state != "success":
            problems.append(f"hw/{prof}: {state} (expected success)")
    if benchmarks_path is not None and (not benchmarks_path.is_file() or benchmarks_path.stat().st_size == 0):
        problems.append(f"{benchmarks_path}: missing or empty")
    return problems


def write_github_outputs(out_path: Path, profiles: list[str]) -> None:
    """Emit run_cpu, run_metal, and profiles outputs for hw-checks.yml."""
    run_metal = "metal-m1max" in profiles
    run_cpu = any(p != "metal-m1max" for p in profiles)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"run_cpu={'true' if run_cpu else 'false'}\n")
        fh.write(f"run_metal={'true' if run_metal else 'false'}\n")
        fh.write(f"profiles={','.join(profiles)}\n")


def _load_statuses(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    if args.statuses_json:
        return parse_statuses(json.loads(Path(args.statuses_json).read_text(encoding="utf-8")))
    if not args.repo:
        raise ValueError("--repo is required unless --statuses-json is given")
    return fetch_statuses(args.repo, args.sha)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sha", required=True, help="Commit SHA to inspect")
    parser.add_argument("--repo", default="", help="GitHub OWNER/REPO for gh api")
    parser.add_argument("--statuses-json", default="", help="Read commit statuses from a JSON file instead of gh api")
    parser.add_argument("--profile", default="all", help="Profile to inspect (all or one profile ID)")
    parser.add_argument("--pr-files", default="", help="File listing changed PR paths (one per line)")
    parser.add_argument("--summary", default="", help="Append Markdown summary to this file")
    parser.add_argument("--github-output", default="", help="Append GitHub Actions step outputs to this file")
    parser.add_argument("--require-tier1", action="store_true", help="Fail unless all tier-1 hw/<profile> are success")
    parser.add_argument("--prerelease", action="store_true", help="Warn instead of failing on missing tier-1 statuses")
    parser.add_argument("--skip-gate", action="store_true", help="Escape hatch: report missing statuses but exit 0")
    parser.add_argument("--benchmarks", default="", help="Optional BENCHMARKS.md path to verify in tier-1 gate")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    pr_files = (
        [line.strip() for line in Path(args.pr_files).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.pr_files
        else None
    )
    profiles, counter = select_target_profiles(args.profile, pr_files)
    statuses = _load_statuses(args)
    heading = "Release tier-1 hardware gate" if args.require_tier1 else "Hardware profile status summary"
    summary = render_summary(args.sha, profiles, statuses, counter, heading)
    sys.stdout.write(summary)
    if args.summary:
        with Path(args.summary).open("a", encoding="utf-8") as fh:
            fh.write(summary)
    if args.github_output:
        write_github_outputs(Path(args.github_output), profiles)
    if not args.require_tier1:
        return 0
    bench = Path(args.benchmarks) if args.benchmarks else None
    problems = evaluate_tier1_gate(statuses, bench)
    if not problems:
        return 0
    detail = "; ".join(problems)
    if args.prerelease or args.skip_gate:
        reason = "prerelease tag" if args.prerelease else "skip_hw_gate enabled"
        print(f"hw-preflight warning ({reason}): {detail}", file=sys.stderr)
        return 0
    print(f"hw-preflight failed: {detail}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
