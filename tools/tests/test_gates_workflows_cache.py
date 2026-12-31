# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import re
import sys
from pathlib import Path

import pytest
import workflows
import workflows_cache
from conftest import write


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["workflows.py", *files])
    return workflows.main()


def with_job(extra: str) -> str:
    return f"name: t\non: push\njobs:\n  a:\n    timeout-minutes: 10\n{extra}\n"


@pytest.mark.parametrize(
    "path_block",
    [
        "          path: ~/.cache/pip",
        "          path: ~/.cache/pre-commit",
        "          path: |\n            ~/.gradle/caches\n            ~/.gradle/wrapper\n            ~/.m2/repository",
        "          path: ~/Library/Caches/org.swift.swiftpm",
        "          path: |\n            work/go\n            ~/go/pkg/mod",
        "          path: |\n            work/pdfium\n            ~/.cache/go-build",
        "          path: /opt/ccache",
        "          path: ${{ runner.temp }}\\ccache",
    ],
)
def test_plain_actions_cache_on_large_paths_is_rejected(repo, monkeypatch, capsys, path_block):
    step = (
        "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        f"        with:\n{path_block}\n          key: k"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert workflows_cache.MSG_PLAIN_CACHE in capsys.readouterr().err
    assert any(workflows_cache.MSG_PLAIN_CACHE in m for _, m in workflows._check_text(".github/workflows/w.yml", text))


@pytest.mark.parametrize(
    "if_line",
    [
        "",
        "        if: ${{ !cancelled() }}\n",
        "        if: ${{ github.event_name == 'push' }}\n",
        "        if: ${{ github.ref == 'refs/heads/main' }}\n",
        "        if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' || true }}\n",
    ],
)
def test_ungated_cache_save_on_large_path_is_rejected(repo, monkeypatch, capsys, if_line):
    step = (
        f"      - name: Save pip\n{if_line}"
        "        uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert workflows_cache.MSG_UNSAFE_CACHE_SAVE in capsys.readouterr().err
    assert any(
        workflows_cache.MSG_UNSAFE_CACHE_SAVE in m for _, m in workflows._check_text(".github/workflows/w.yml", text)
    )


def test_restore_and_main_gated_save_and_small_cache_pass(repo, monkeypatch):
    steps = (
        "      - id: cache-pip\n"
        "        uses: actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k\n"
        "      - name: Save pip\n"
        "        if: ${{ !cancelled() && github.event_name == 'push' && github.ref == 'refs/heads/main' "
        "&& steps.cache-pip.outputs.cache-hit != 'true' }}\n"
        "        uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k\n"
        "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: work/small-stamp\n          key: small-k\n"
        "      # uses: actions/cache@abc with path: ~/.cache/pip\n"
        "      - run: |\n          echo 'uses: actions/cache@abc path: ~/.cache/pip'\n"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{steps}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0
    assert workflows._check_text(".github/workflows/w.yml", text) == []


def test_flow_and_yaml_structural_cache_checks(repo, monkeypatch):
    flow = '      - { uses: actions/cache@abc, with: { path: "~/.cache/pip", key: k } }'
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{flow}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert any(workflows_cache.MSG_PLAIN_CACHE in m for _, m in workflows._check_text(".github/workflows/w.yml", text))

    problems: list[tuple[str, str]] = []
    workflows_cache.check_yaml_step("w.yml", {"uses": 123}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/checkout@abc"}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/cache@abc", "with": {"path": 42}}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/cache@abc", "with": {"path": ["~/.gradle"]}}, problems)
    workflows_cache.check_yaml_step(
        "w.yml",
        {"uses": "actions/cache/save@abc", "with": {"path": "~/Library/Caches/org.swift.swiftpm"}},
        problems,
    )
    assert [tag for tag, _ in problems] == ["large-cache", "large-cache-save"]


def cache_names(text: str) -> list[tuple[str, str, str]]:
    """(job, "key" or "restore-keys", name up to its first expression) of every cache name in a workflow."""
    found = []
    for job in re.finditer(r"^  ([\w-]+):\n((?:(?!^  \S).*\n)*)", text.split("\njobs:\n", 1)[-1] + "\n", re.MULTILINE):
        for kind, first, more in re.findall(
            r"^ +(key|restore-keys): *(.*)\n((?:^ {12,}[^\s:]+\n)*)", job.group(2), re.MULTILINE
        ):
            for name in [first, *more.split("\n")]:
                if name.strip(" |"):
                    found.append((job.group(1), kind, name.strip().split("${{", 1)[0]))
    return found


def foreign_restores(text: str) -> list[str]:
    """Jobs may share one cache under the same name; a longer name is another cache."""
    names = cache_names(text)
    return [
        f"{job}: '{prefix}' also restores the cache of {other} ('{key}')"
        for job, kind, prefix in names
        if kind == "restore-keys"
        for other, other_kind, key in names
        if other_kind == "key" and other != job and key != prefix and key.startswith(prefix)
    ]


def test_a_restore_prefix_that_matches_the_cache_of_another_job_is_found():
    step = "    steps:\n      - with:\n          key: {0}-${{{{ github.sha }}}}\n          restore-keys: {0}-\n"
    jobs = "name: t\njobs:\n  a:\n" + step.format("cc-win") + "  b:\n"
    assert foreign_restores(jobs + step.format("cc-win-cuda")) == [
        "a: 'cc-win-' also restores the cache of b ('cc-win-cuda-')"
    ]
    assert foreign_restores(jobs + step.format("cc-lin")) == []


@pytest.mark.parametrize("name", ["tests", "mobile"])
def test_no_job_restores_the_cache_of_another_job(name):
    # GitHub takes the newest cache whose key starts with the prefix, whichever job saved it
    path = Path(__file__).resolve().parents[2] / f".github/workflows/{name}.yml"
    text = path.read_text(encoding="utf-8")
    assert any(kind == "key" for _, kind, _ in cache_names(text))
    assert foreign_restores(text) == []


@pytest.mark.parametrize(
    ("wf_name", "body"),
    [
        (
            "release.yml",
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n"
                "      - uses: actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
                "        with:\n          path: /opt/ccache\n          key: k"
            ),
        ),
        (
            "release-mobile.yml",
            with_job(
                "    runs-on: ubuntu-latest\n    env:\n      CMAKE_CXX_COMPILER_LAUNCHER: ccache\n"
                "    steps:\n      - run: true"
            ),
        ),
    ],
)
def test_release_workflows_reject_actions_cache_and_compiler_cache(repo, monkeypatch, capsys, wf_name, body):
    rel = f".github/workflows/{wf_name}"
    write(repo, rel, body)
    assert run(monkeypatch, rel) == 1
    assert workflows_cache.MSG_RELEASE_CACHE in capsys.readouterr().err
    assert any(workflows_cache.MSG_RELEASE_CACHE in m for _, m in workflows._check_text(rel, body))


def test_release_workflows_allow_disabled_compiler_cache_scrub(repo, monkeypatch):
    text = (
        "name: release\non:\n  push:\n    tags: ['v*']\npermissions: {}\n"
        "env:\n  CCACHE_DISABLE: '1'\n  CMAKE_CXX_COMPILER_LAUNCHER: ''\n"
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 30\n    steps:\n      - run: true\n"
    )
    rel = ".github/workflows/release.yml"
    write(repo, rel, text)
    assert run(monkeypatch, rel) == 0
    problems: list[tuple[str, str]] = []
    workflows_cache.check_yaml_step(rel, {"uses": "actions/cache/restore@abc"}, problems)
    assert [tag for tag, _ in problems] == ["release-cache"]
