# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Fails a pytest run that skipped a test for a reason its job did not expect (#1645).

A skip is green in pytest, so a test that stopped running because a package was missing went unseen. The job that runs
pytest names the skip reasons it accepts with `--expected-skip REGEX` (a search on the reason text, repeatable). Without
the option the plugin only reports; with it, any other reason turns the exit status red.
"""

import re

import pytest

_REASON_PREFIX = "Skipped: "
_SKIPPED: list = []


def pytest_addoption(parser):
    parser.addoption(
        "--expected-skip",
        action="append",
        default=None,
        metavar="REGEX",
        help="skip reason this job accepts (searched in the reason); any other skip fails the run",
    )


def _reason(report) -> str:
    longrepr = report.longrepr
    text = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
    return text.removeprefix(_REASON_PREFIX)


def pytest_configure(config):
    _SKIPPED.clear()
    config._unexpected_skips = {}


def unexpected_skips(config, reports) -> dict[str, list[str]]:
    patterns = [re.compile(p) for p in config.getoption("--expected-skip") or []]
    found: dict[str, list[str]] = {}
    for report in reports:
        reason = _reason(report)
        if not any(p.search(reason) for p in patterns):
            found.setdefault(reason, []).append(report.nodeid)
    return found


def pytest_runtest_logreport(report):
    if report.skipped:
        _SKIPPED.append(report)


def pytest_collectreport(report):
    """A module-level skip (`importorskip` at the top of a file) is reported while collecting."""
    if report.skipped:
        _SKIPPED.append(report)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    config = session.config
    if config.getoption("--expected-skip") is None or not _SKIPPED:
        return
    found = unexpected_skips(config, _SKIPPED)
    config._unexpected_skips = found
    # a run whose only modules skip at import ends with NO_TESTS_COLLECTED
    if found and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, config):
    found = getattr(config, "_unexpected_skips", {})
    if not found:
        return
    terminalreporter.section("unexpected skips", red=True)
    for reason, ids in found.items():
        terminalreporter.line(f"skipped for a reason this job does not expect: {reason}", red=True)
        for node in ids[:5]:
            terminalreporter.line(f"    {node}")
    terminalreporter.line(
        "Fix the cause (a missing package or tool), or add the reason to the job's --expected-skip list."
    )
